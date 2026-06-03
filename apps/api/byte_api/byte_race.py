"""Pure-asyncio concurrency primitives for orchestration.

These back the hedged-call and stream-mend seams of the orchestration program.
Hard rules for this layer:

* stdlib + asyncio only -- no database, no I/O, no provider calls;
* the orchestration helpers themselves never raise (a failing factory awaitable
  is captured as a loser, not propagated; a failing meter callback is swallowed);
* every task that is launched is also settled or awaited -- a cancelled in-flight
  task is awaited with its CancelledError suppressed so no orphan task or
  un-awaited-coroutine warning ever escapes.

Public surface:

* ``race_first_accepted`` -- launch deferred awaitables with bounded concurrency,
  return the first result the acceptance predicate approves, and surface every
  other settled outcome as a loser (for callers to meter discarded spend).
* ``overlap_dedup`` -- splice a fresh provider continuation onto an already
  emitted prefix without repeating the duplicated seam.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

__all__ = ["overlap_dedup", "race_first_accepted"]


async def _settle_pending(
    pending: set[asyncio.Task[Any]],
    losers: list[Any],
    on_loser: Callable[[Any], Any] | None,
) -> None:
    """Cancel and drain every still-running task, recording known outcomes.

    Each task is cancelled, then awaited so its CancelledError (or any late
    result/exception) is consumed -- this is what prevents orphan-task warnings.
    A task that had already produced a value or a non-cancellation exception
    before we got to it still counts as a loser and is metered.
    """
    for task in pending:
        task.cancel()
    for task in pending:
        try:
            outcome: Any = await task
        except asyncio.CancelledError:
            # Cancellation is the expected shutdown path; nothing to meter and
            # nothing to record -- the task never produced a usable outcome.
            continue
        except Exception as exc:  # a losing await may fail; capture, never propagate.
            _record_loser(exc, losers, on_loser)
        else:
            _record_loser(outcome, losers, on_loser)


def _record_loser(
    outcome: Any,
    losers: list[Any],
    on_loser: Callable[[Any], Any] | None,
) -> None:
    """Append a settled non-winning outcome and fire the meter callback safely."""
    losers.append(outcome)
    if on_loser is None:
        return
    # A metering error must never break the race or mask the winner.
    with contextlib.suppress(Exception):
        on_loser(outcome)


async def race_first_accepted(
    factories: list[Callable[[], Awaitable[Any]]],
    accept: Callable[[Any], Any],
    *,
    max_concurrency: int = 2,
    on_loser: Callable[[Any], Any] | None = None,
) -> tuple[Any, list[Any]]:
    """Race deferred awaitables and return the first accepted result.

    ``factories`` is a list of zero-arg callables, each returning a fresh
    awaitable (a *deferred* task -- nothing runs until we call the factory).
    Up to ``max_concurrency`` awaitables run at once; as each settles, the first
    result ``r`` for which ``accept(r)`` is truthy is the winner. On a win every
    still-running task is cancelled and awaited, and ``(r, losers)`` is returned
    where ``losers`` holds the already-settled non-winning outcomes (results or
    exception objects). Not-yet-started factories are launched only as slots free
    up, until a winner appears or the factories are exhausted.

    For every loser whose outcome is known -- a rejected result, a captured
    exception, or a pre-settled task drained at cancellation time -- ``on_loser``
    is invoked (callers use it to meter discarded provider spend). Each callback
    is wrapped so a metering error cannot break the race.

    A factory or its awaitable that raises is captured as a loser (the exception
    object), never propagated. If no factory is accepted, ``(None, outcomes)`` is
    returned with every settled outcome. The helper itself does not raise.
    """
    losers: list[Any] = []
    pending: set[asyncio.Task[Any]] = set()
    next_index = 0
    total = len(factories)
    # A non-positive cap would launch nothing and spin forever; clamp to >= 1.
    slots = max(1, max_concurrency)

    def _start_next() -> None:
        nonlocal next_index
        while len(pending) < slots and next_index < total:
            factory = factories[next_index]
            current = next_index
            next_index += 1
            try:
                awaitable = factory()
            except Exception as exc:  # a factory may fail before producing an awaitable.
                # Treat a factory that raises on construction as a settled loser;
                # there is no task to track for it.
                _record_loser(exc, losers, on_loser)
                continue
            task = asyncio.ensure_future(awaitable)
            # Tag the task so a deterministic tie-break on simultaneous completion
            # preserves the factory submission order.
            task.byte_seq = current  # type: ignore[attr-defined]
            pending.add(task)

    try:
        _start_next()
        while pending:
            done, still_pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            pending = set(still_pending)
            # Settle completions in submission order so ties are deterministic.
            ordered = sorted(done, key=lambda t: getattr(t, "byte_seq", 0))
            for position, task in enumerate(ordered):
                exc = task.exception()
                if exc is not None:
                    _record_loser(exc, losers, on_loser)
                    continue
                result = task.result()
                accepted = False
                with contextlib.suppress(Exception):
                    accepted = bool(accept(result))
                if accepted:
                    # Winner: drain everything still in flight as losers. That is
                    # the unprocessed remainder of THIS completed batch (already
                    # settled tasks that sort after the winner) plus every task
                    # still running. Both sets must be metered and awaited so no
                    # discarded outcome is dropped and no task is left dangling.
                    leftover = set(ordered[position + 1:]) | pending
                    await _settle_pending(leftover, losers, on_loser)
                    return result, losers
                _record_loser(result, losers, on_loser)
            # A slot may have freed up; backfill from the unstarted factories.
            _start_next()
    except asyncio.CancelledError:
        # If the caller cancels the race, do not leave tasks dangling.
        await _settle_pending(pending, losers, on_loser)
        raise

    return None, losers


def overlap_dedup(emitted: str, continuation: str, *, max_overlap: int = 256) -> str:
    """Drop the continuation prefix that duplicates the tail of what was emitted.

    For stream-mend: a stream fails after emitting ``emitted`` and a fresh
    provider ``continuation`` is spliced in. Find the largest ``k`` in
    ``[0, min(len(emitted), len(continuation), max_overlap)]`` such that
    ``emitted[-k:] == continuation[:k]`` and return ``continuation[k:]``. With no
    overlap (or either input empty) ``continuation`` is returned unchanged. Pure,
    deterministic, never raises.
    """
    if not emitted or not continuation:
        return continuation
    cap = min(len(emitted), len(continuation), max(0, max_overlap))
    # Walk down from the largest feasible seam; the first match is the longest.
    for k in range(cap, 0, -1):
        if emitted[-k:] == continuation[:k]:
            return continuation[k:]
    return continuation
