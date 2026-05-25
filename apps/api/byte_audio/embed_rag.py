"""byte_voice_embed_rag — segment-level embeddings for time-anchored Q&A.

Embeds each transcript segment via the user's wired embedding provider
(through `byte_embedding_cache`). When the user asks "what did they say
at 3:14?", `expand_request_attachments` queries this index and injects
the top-k matching segments + word timings instead of the dense gist.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SegmentMatch:
    segment_id: int
    transcript_id: str
    start_ms: int
    end_ms: int
    text: str
    similarity: float


async def upsert_segment_embedding(*, org_id: int, segment_id: int, text: str) -> None:
    # Phase 2 stub. Embeddings will flow through byte_embedding_cache.upsert
    # once the user's embedding alias is resolved by the arbiter. Intake
    # already persists the row id so this only needs to attach the vector.
    _ = (org_id, segment_id, text)


async def search(*, org_id: int, attachment_id: str, question: str, k: int = 4) -> list[SegmentMatch]:
    # Phase 2 stub. Real search lands once the embedding alias is wired.
    _ = (org_id, attachment_id, question, k)
    return []
