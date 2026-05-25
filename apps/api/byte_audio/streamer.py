"""byte_voice_streamer — WebSocket partial-transcript fanout.

Phase 2 ships the contract; real streaming (live mic → partial transcript)
lands once the provider supports a WebSocket transcription endpoint. For
short uploads, the streamer simply yields the final transcript as a single
chunk so the UI's progress indicator can wire to it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass(slots=True)
class StreamChunk:
    seq: int
    start_ms: int
    end_ms: int
    text: str
    is_final: bool


async def stream(*, org_id: int, transcript_id: str) -> AsyncIterator[StreamChunk]:
    # Phase 2 stub. Real implementation reads `ByteVoiceSegment` rows as they
    # land (poll or async notify) and forwards each.
    _ = (org_id, transcript_id)
    if False:  # pragma: no cover - generator typing
        yield StreamChunk(seq=0, start_ms=0, end_ms=0, text="", is_final=False)
