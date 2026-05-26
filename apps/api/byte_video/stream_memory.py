"""byte_video_stream_memory — sparse memory ring for streamed (live) video.

Phase 3 ships the contract; orchestrator population lands when live
screencast intake comes online. Memory entries are scene-grained, ordered
by recency, and capped to keep RAM bounded on a Fargate task.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class StreamMemoryEntry:
    scene_ordinal: int
    summary: str
    timestamp_ms: int


class StreamMemory:
    def __init__(self, *, capacity: int = 32) -> None:
        self._ring: deque[StreamMemoryEntry] = deque(maxlen=capacity)

    def remember(self, entry: StreamMemoryEntry) -> None:
        self._ring.append(entry)

    def recent(self, limit: int | None = None) -> list[StreamMemoryEntry]:
        entries = list(self._ring)
        return entries if limit is None else entries[-limit:]

    def __len__(self) -> int:
        return len(self._ring)
