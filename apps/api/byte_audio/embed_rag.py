"""byte_voice_embed_rag — segment-level embeddings for time-anchored Q&A.

Embeds transcript segments via the user's wired embedding provider (through
``byte_rag.embedder``, which memoizes every vector in ``byte_embedding_cache`` so a
repeat embed is free and survives restarts via the persistent L2). When the user asks
"what did they say at 3:14?", the voice search blends these dense vectors with the
lexical floor and injects the top-k matching segments + word timings.

Graceful degradation: every helper returns ``None`` on a model-less box (no local
embedder configured), which is the signal for the caller to fall back to its pure
lexical path. Nothing here ever raises on the request path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class SegmentMatch:
    segment_id: int
    transcript_id: str
    start_ms: int
    end_ms: int
    text: str
    similarity: float


def embed_segments(texts: list[str]) -> list[list[float]] | None:
    """Embed each segment text, recording every vector into ``byte_embedding_cache``.

    Returns one vector per input (index-aligned), ``[]`` for an empty input, or ``None``
    when no local embedder is available. Never raises."""
    if not texts:
        return []
    try:
        from byte_rag.embedder import embed_texts

        return embed_texts(texts)
    except Exception:
        return None


def embed_query(text: str) -> list[float] | None:
    """Embed a single query string, or ``None`` when unavailable / empty."""
    if not text or not text.strip():
        return None
    vectors = embed_segments([text])
    if not vectors:
        return None
    return vectors[0]


def cosine(a: list[float] | None, b: list[float] | None) -> float:
    """Cosine similarity in ``[-1, 1]`` (0.0 for any missing / zero / mismatched vector)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


async def upsert_segment_embedding(*, org_id: int, segment_id: int, text: str) -> None:
    """Compute + cache the embedding for one segment (best-effort, records into the cache)."""
    _ = (org_id, segment_id)
    embed_query(text)


async def search(*, org_id: int, attachment_id: str, question: str, k: int = 4) -> list[SegmentMatch]:
    # The route-level blend in media_routes owns the ranked search (it already has the segment
    # rows + the lexical floor); this remains a thin programmatic entry point.
    _ = (org_id, attachment_id, question, k)
    return []
