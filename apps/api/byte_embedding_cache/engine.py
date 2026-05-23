"""Process-wide LRU for embedding vectors.

Embeddings are deterministic functions of (text, model). Bytevion currently
re-embeds on every RAG query and every semantic-cache write -- pure waste. This
module wraps the slow call: lookup first, compute-and-store on miss. Bounded
LRU per (provider, model) so memory stays predictable.

Callers integrate by replacing `compute_embedding(text)` with:
    vec = cached_embedding(text, model="bge-small", provider="local")
    if vec is None:
        vec = compute_embedding(text)
        record_embedding(text, vec, model="bge-small", provider="local")
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any

_MAX_PER_BUCKET = 4096
_BUCKETS: dict[str, OrderedDict[str, list[float]]] = {}
_LOCK = threading.Lock()


def _bucket_key(provider: str, model: str) -> str:
    return f"{provider}:{model}"


def _text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def cached_embedding(text: str, *, model: str = "", provider: str = "") -> list[float] | None:
    if not text:
        return None
    bucket_key = _bucket_key(provider, model)
    text_key = _text_key(text)
    with _LOCK:
        bucket = _BUCKETS.get(bucket_key)
        if bucket is None:
            return None
        vec = bucket.get(text_key)
        if vec is None:
            return None
        bucket.move_to_end(text_key)
        return list(vec)


def record_embedding(text: str, vector: list[float] | tuple[float, ...], *, model: str = "", provider: str = "") -> None:
    if not text or not vector:
        return
    bucket_key = _bucket_key(provider, model)
    text_key = _text_key(text)
    payload = [float(v) for v in vector]
    with _LOCK:
        bucket = _BUCKETS.setdefault(bucket_key, OrderedDict())
        bucket[text_key] = payload
        bucket.move_to_end(text_key)
        while len(bucket) > _MAX_PER_BUCKET:
            bucket.popitem(last=False)


def reset_embedding_cache() -> None:
    with _LOCK:
        _BUCKETS.clear()


def cache_stats() -> dict[str, Any]:
    with _LOCK:
        return {
            "buckets": len(_BUCKETS),
            "entries": sum(len(b) for b in _BUCKETS.values()),
            "max_per_bucket": _MAX_PER_BUCKET,
        }


__all__ = ["cache_stats", "cached_embedding", "record_embedding", "reset_embedding_cache"]
