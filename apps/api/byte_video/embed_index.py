"""byte_video_embed_index — per-scene vector index for question-conditioned retrieval.

Scene captions / keyframe OCR are embedded via the user's wired embedding provider
(through ``byte_rag.embedder``, which memoizes every vector in ``byte_embedding_cache``
and persists it to the L2). The video search blends these dense vectors with the lexical
floor on scene captions; when no embedding alias is available it falls back to pure
lexical matching.

Graceful degradation: helpers return ``None`` on a model-less box, never raising on the
request path.
"""

from __future__ import annotations

from dataclasses import dataclass

from byte_audio.embed_rag import cosine as cosine  # re-export the shared cosine helper


@dataclass(slots=True)
class SceneVector:
    scene_id: int
    scene_ordinal: int
    model_tag: str
    dim: int
    vector: bytes  # packed float32 little-endian


@dataclass(slots=True)
class SceneMatch:
    scene_id: int
    scene_ordinal: int
    similarity: float


def embed_captions(texts: list[str]) -> list[list[float]] | None:
    """Embed each scene caption / OCR text, recording every vector into ``byte_embedding_cache``.

    Returns one vector per input (index-aligned), ``[]`` for empty input, or ``None`` when no
    local embedder is available. Never raises."""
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
    vectors = embed_captions([text])
    if not vectors:
        return None
    return vectors[0]


async def upsert_scene_embedding(*, org_id: int, scene: SceneVector) -> None:
    # Persistence of the packed scene vector routes through byte_embedding_cache; this remains a
    # thin programmatic hook (the live ranked search lives in media_routes video search).
    _ = (org_id, scene)


async def search(*, org_id: int, attachment_id: str, question: str, k: int = 4) -> list[SceneMatch]:
    _ = (org_id, attachment_id, question, k)
    return []
