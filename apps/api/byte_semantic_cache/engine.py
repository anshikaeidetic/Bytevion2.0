"""Semantic pre-call response cache.

The existing `cache_reuse` table catches exact-prompt-hash hits. Semantically
identical prompts ("401k tax rules" vs "How is a 401k taxed?") miss it. This
module adds a per-(org, alias) in-memory LRU keyed by a hashed bag-of-words
embedding. Lookups return a hit when cosine similarity exceeds a threshold.

The embedding is deterministic and dependency-free: a fixed-dim sparse vector
derived from token hashes. It's weaker than a real model embedding but it's
free and beats no semantic layer at all. The interface is shaped so an
external embedder (text-embedding-3-small, bge-small-en-v1.5) can be swapped
in later without changing callers.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

_EMBEDDING_DIM = 256
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "the", "this", "that",
    "to", "was", "were", "with", "you", "your",
}
_DEFAULT_THRESHOLD = 0.88  # cosine similarity floor for a hit
_MAX_ENTRIES_PER_BUCKET = 256
_DEFAULT_TTL_SECONDS = 60 * 60 * 24  # 24h


@dataclass(slots=True)
class _CachedEntry:
    prompt: str
    vector: dict[int, float]
    norm: float
    content: str
    prompt_tokens: int
    completion_tokens: int
    stored_at: float


@dataclass(slots=True)
class SemanticCacheHit:
    content: str
    similarity: float
    prompt_tokens: int
    completion_tokens: int
    matched_prompt_preview: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "similarity": round(self.similarity, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "matched_prompt_preview": self.matched_prompt_preview[:120],
        }


_BUCKETS: dict[str, OrderedDict[str, _CachedEntry]] = {}
_LOCK = threading.Lock()


def _bucket_key(org_id: int, alias: str) -> str:
    return f"{org_id}:{alias}"


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1 and t.lower() not in _STOPWORDS]


def _embed(text: str) -> tuple[dict[int, float], float]:
    """Hashed bag-of-words: token sha1 -> bucket index in [0, _EMBEDDING_DIM).
    Returns (sparse vector, L2 norm)."""
    tokens = _tokenize(text)
    if not tokens:
        return {}, 0.0
    vec: dict[int, float] = {}
    for token in tokens:
        idx = int.from_bytes(hashlib.sha1(token.encode("utf-8")).digest()[:4], "big") % _EMBEDDING_DIM
        vec[idx] = vec.get(idx, 0.0) + 1.0
    # L2 normalize so cosine is just the dot product.
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return vec, norm


def _cosine(vec_a: dict[int, float], norm_a: float, vec_b: dict[int, float], norm_b: float) -> float:
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    smaller, larger = (vec_a, vec_b) if len(vec_a) <= len(vec_b) else (vec_b, vec_a)
    dot = sum(value * larger.get(key, 0.0) for key, value in smaller.items())
    return dot / (norm_a * norm_b)


def _prune_expired(bucket: OrderedDict[str, _CachedEntry], now: float, ttl: float) -> None:
    expired_keys = [k for k, entry in bucket.items() if now - entry.stored_at > ttl]
    for key in expired_keys:
        bucket.pop(key, None)


def lookup_semantic_response(
    *,
    org_id: int,
    alias: str,
    prompt: str,
    threshold: float = _DEFAULT_THRESHOLD,
    ttl_seconds: float = _DEFAULT_TTL_SECONDS,
) -> SemanticCacheHit | None:
    """Return a cached response whose stored prompt is at least `threshold`
    cosine-similar to `prompt`. None when no qualifying neighbour exists."""
    bucket_key = _bucket_key(org_id, alias)
    query_vec, query_norm = _embed(prompt)
    if query_norm == 0.0:
        return None
    now = time.monotonic()
    with _LOCK:
        bucket = _BUCKETS.get(bucket_key)
        if bucket is None:
            return None
        _prune_expired(bucket, now, ttl_seconds)
        best_key = ""
        best_score = 0.0
        best_entry: _CachedEntry | None = None
        for key, entry in bucket.items():
            score = _cosine(query_vec, query_norm, entry.vector, entry.norm)
            if score > best_score:
                best_score = score
                best_entry = entry
                best_key = key
        if best_entry is None or best_score < threshold:
            return None
        # Touch the entry so LRU keeps it warm.
        bucket.move_to_end(best_key)
        return SemanticCacheHit(
            content=best_entry.content,
            similarity=best_score,
            prompt_tokens=best_entry.prompt_tokens,
            completion_tokens=best_entry.completion_tokens,
            matched_prompt_preview=best_entry.prompt,
        )


def record_semantic_response(
    *,
    org_id: int,
    alias: str,
    prompt: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    """Add this prompt/answer to the bucket so future semantically-similar
    requests can short-circuit. Evicts the oldest entry when the bucket is
    full."""
    if not prompt.strip() or not content.strip():
        return
    bucket_key = _bucket_key(org_id, alias)
    vec, norm = _embed(prompt)
    if norm == 0.0:
        return
    entry = _CachedEntry(
        prompt=prompt[:512],
        vector=vec,
        norm=norm,
        content=content,
        prompt_tokens=int(prompt_tokens),
        completion_tokens=int(completion_tokens),
        stored_at=time.monotonic(),
    )
    cache_key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]
    with _LOCK:
        bucket = _BUCKETS.setdefault(bucket_key, OrderedDict())
        bucket[cache_key] = entry
        bucket.move_to_end(cache_key)
        while len(bucket) > _MAX_ENTRIES_PER_BUCKET:
            bucket.popitem(last=False)


def reset_semantic_cache() -> None:
    with _LOCK:
        _BUCKETS.clear()


__all__ = [
    "SemanticCacheHit",
    "lookup_semantic_response",
    "record_semantic_response",
    "reset_semantic_cache",
]
