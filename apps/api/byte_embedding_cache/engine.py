"""Process-wide LRU for embedding vectors with an optional persistent L2.

Embeddings are deterministic functions of (text, model). Bytevion currently
re-embeds on every RAG query and every semantic-cache write -- pure waste. This
module wraps the slow call: lookup first, compute-and-store on miss. Bounded
LRU per (provider, model) so memory stays predictable.

The fast path is a process-local L1 LRU (`_BUCKETS`). An optional L2 store can
be bound by the integrator to survive restarts and share vectors across
processes (read-through on L1 miss, write-through on record). L2 is fully
injectable via the `EmbeddingStore` protocol so this module stays
dependency-free and unit-testable: it never imports the DB. When no L2 is bound
the behavior is byte-identical to the pure-L1 LRU.

Callers integrate by replacing `compute_embedding(text)` with:
    vec = cached_embedding(text, model="bge-small", provider="local")
    if vec is None:
        vec = compute_embedding(text)
        record_embedding(text, vec, model="bge-small", provider="local")

The integrator binds persistence at boot:
    set_persistent_store(DbEmbeddingStore(...))
    warm_start_from(get_persistent_store().warm(top_k))
"""

from __future__ import annotations

import contextlib
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

_MAX_PER_BUCKET = 4096
_BUCKETS: dict[str, OrderedDict[str, list[float]]] = {}
_LOCK = threading.Lock()

# L2 counters. Guarded by _LOCK alongside the buckets so cache_stats() reads a
# consistent snapshot. Persisted hits/gets are best-effort observability only.
_L2_GETS = 0
_L2_HITS = 0
_WARM_LOADED = 0


@runtime_checkable
class EmbeddingStore(Protocol):
    """Persistent L2 backing store for embedding vectors.

    Bound by the integrator via `set_persistent_store`. Implementations are
    expected to key on the content-addressed `(provider, model, text_hash)`
    triple. Every method is best-effort from the engine's perspective: raising
    must never break the L1 fast path, so the engine swallows L2 errors and
    falls back to recompute.
    """

    def get(self, provider: str, model: str, text_hash: str) -> list[float] | None:
        """Return the persisted vector for the triple, or None on miss."""
        ...

    def put(self, provider: str, model: str, text_hash: str, vector: list[float]) -> None:
        """Persist the vector for the triple. Idempotent / upsert."""
        ...

    def warm(self, top_k: int) -> Iterable[tuple[str, str, str, list[float]]]:
        """Yield up to top_k `(provider, model, text_hash, vector)` rows to preload L1."""
        ...


_L2: EmbeddingStore | None = None


def set_persistent_store(store: EmbeddingStore) -> None:
    """Bind the L2 persistent store. None-equivalent behavior via clear_persistent_store."""
    global _L2
    _L2 = store


def clear_persistent_store() -> None:
    """Unbind the L2 store, reverting to pure-L1 (today's) behavior."""
    global _L2
    _L2 = None


def get_persistent_store() -> EmbeddingStore | None:
    """Return the currently bound L2 store, or None."""
    return _L2


def _bucket_key(provider: str, model: str) -> str:
    return f"{provider}:{model}"


def _text_key(text: str) -> str:
    # sha256 content address: collision-safe across the whole corpus so the
    # same key is a safe cross-process / cross-org dedup handle in L2.
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _l1_get(bucket_key: str, text_key: str) -> list[float] | None:
    """L1-only read under lock. Returns a copy on hit, None on miss."""
    bucket = _BUCKETS.get(bucket_key)
    if bucket is None:
        return None
    vec = bucket.get(text_key)
    if vec is None:
        return None
    bucket.move_to_end(text_key)
    return list(vec)


def _l1_put(bucket_key: str, text_key: str, payload: list[float]) -> None:
    """L1-only write under lock with LRU eviction. payload is stored as-is."""
    bucket = _BUCKETS.setdefault(bucket_key, OrderedDict())
    bucket[text_key] = payload
    bucket.move_to_end(text_key)
    while len(bucket) > _MAX_PER_BUCKET:
        bucket.popitem(last=False)


def cached_embedding(text: str, *, model: str = "", provider: str = "") -> list[float] | None:
    """Read-through lookup. L1 hit returns a copy; on L1 miss, try L2 (if bound).

    On an L2 hit the vector is promoted into L1 and a copy is returned. L2 is
    queried outside the lock (it may do I/O) and any L2 error is swallowed,
    degrading cleanly to a miss.
    """
    if not text:
        return None
    bucket_key = _bucket_key(provider, model)
    text_key = _text_key(text)
    with _LOCK:
        hit = _l1_get(bucket_key, text_key)
        if hit is not None:
            return hit
        store = _L2
    if store is None:
        return None
    # L2 read-through. Done without the lock; best-effort. Any failure (the
    # store raising, or returning a non-numeric payload) degrades to a clean
    # miss so a misbehaving L2 can never be worse than no L2.
    payload: list[float] | None = None
    try:
        persisted = store.get(provider, model, text_key)
        if persisted:
            payload = [float(v) for v in persisted]
    except Exception:
        payload = None
    with _LOCK:
        global _L2_GETS, _L2_HITS
        _L2_GETS += 1
        if payload is None:
            return None
        _L2_HITS += 1
        _l1_put(bucket_key, text_key, payload)
        return list(payload)


def record_embedding(text: str, vector: list[float] | tuple[float, ...], *, model: str = "", provider: str = "") -> None:
    """Write-through store. Always writes L1; also writes L2 (if bound), best-effort.

    An L2 failure must never break the L1 write, so the L2 put runs outside the
    lock with its error swallowed.
    """
    if not text or not vector:
        return
    bucket_key = _bucket_key(provider, model)
    text_key = _text_key(text)
    payload = [float(v) for v in vector]
    with _LOCK:
        _l1_put(bucket_key, text_key, payload)
        store = _L2
    if store is None:
        return
    # L2 write-through. Best-effort; an L2 error never reaches the caller.
    with contextlib.suppress(Exception):
        store.put(provider, model, text_key, list(payload))


def warm_start_from(entries: Iterable[tuple[str, str, str, list[float]]]) -> int:
    """Preload L1 buckets from persisted entries (the integrator's boot hook).

    Pure: takes any iterable of `(provider, model, text_hash, vector)` tuples
    (typically `get_persistent_store().warm(top_k)`) and loads them straight
    into L1, respecting `_MAX_PER_BUCKET`. No recompute, no DB. Malformed or
    empty rows are skipped. Returns the count loaded. The whole drain is
    wrapped so a faulty iterator can never crash boot.
    """
    loaded = 0
    with _LOCK:
        global _WARM_LOADED
        try:
            for entry in entries:
                try:
                    provider, model, text_hash, vector = entry
                except (TypeError, ValueError):
                    continue
                if not text_hash or not vector:
                    continue
                payload = [float(v) for v in vector]
                _l1_put(_bucket_key(provider, model), text_hash, payload)
                loaded += 1
        except Exception:
            pass
        _WARM_LOADED += loaded
    return loaded


# Backwards-friendly alias for the integrator's boot hook.
warm_from = warm_start_from


def reset_embedding_cache() -> None:
    """Clear L1 and all L2 observability counters. Does not touch the L2 binding."""
    with _LOCK:
        global _L2_GETS, _L2_HITS, _WARM_LOADED
        _BUCKETS.clear()
        _L2_GETS = 0
        _L2_HITS = 0
        _WARM_LOADED = 0


def cache_stats() -> dict[str, Any]:
    with _LOCK:
        return {
            "buckets": len(_BUCKETS),
            "entries": sum(len(b) for b in _BUCKETS.values()),
            "max_per_bucket": _MAX_PER_BUCKET,
            "l2_enabled": _L2 is not None,
            "l2_gets": _L2_GETS,
            "l2_hits": _L2_HITS,
            "warm_loaded": _WARM_LOADED,
        }


__all__ = [
    "EmbeddingStore",
    "cache_stats",
    "cached_embedding",
    "clear_persistent_store",
    "get_persistent_store",
    "record_embedding",
    "reset_embedding_cache",
    "set_persistent_store",
    "warm_from",
    "warm_start_from",
]
