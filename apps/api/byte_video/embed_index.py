"""byte_video_embed_index — per-scene vector index for question-conditioned retrieval.

Phase 3 ships the index shape. Embeddings come from the user's wired
embedding alias (resolved by the provider arbiter); when no embedding
alias is available, retrieval falls back to lexical matching on scene
captions inside `_voice_search_impl`-style helpers.
"""

from __future__ import annotations

from dataclasses import dataclass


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


async def upsert_scene_embedding(*, org_id: int, scene: SceneVector) -> None:
    # Phase 3 stub. Real persistence routes through byte_embedding_cache once
    # the arbiter resolves the user's embedding alias.
    _ = (org_id, scene)


async def search(*, org_id: int, attachment_id: str, question: str, k: int = 4) -> list[SceneMatch]:
    # Phase 3 stub. Lexical fallback lives in media_routes voice search; the
    # vector path lights up alongside the arbiter.
    _ = (org_id, attachment_id, question, k)
    return []
