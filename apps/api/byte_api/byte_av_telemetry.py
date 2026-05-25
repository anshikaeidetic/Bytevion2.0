"""Lightweight instrumentation hooks for the media pipeline.

Decorators and helpers used by `byte_av_orchestrator` to write spans and
counters into `ByteRequest.decision_trace_json` / `attribution_json` and into
`ByteAuditEvent`. Stub for Phase 1 — the orchestrator wires real spans in
Phase 2 / 3 when audio + video pipelines come online.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")


class MediaSpan:
    __slots__ = ("end_ms", "fields", "name", "start_ms")

    def __init__(self, name: str) -> None:
        self.name = name
        self.start_ms = int(time.perf_counter() * 1000)
        self.end_ms = 0
        self.fields: dict[str, Any] = {}

    def close(self, **fields: Any) -> None:
        self.end_ms = int(time.perf_counter() * 1000)
        if fields:
            self.fields.update(fields)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "duration_ms": max(0, self.end_ms - self.start_ms),
            **self.fields,
        }


def open_span(name: str) -> MediaSpan:
    return MediaSpan(name)


async def timed(name: str, func: Callable[[], Awaitable[T]]) -> tuple[T, MediaSpan]:
    span = open_span(name)
    try:
        result = await func()
        span.close(status="ok")
        return result, span
    except Exception as exc:
        span.close(status="error", error=type(exc).__name__)
        raise
