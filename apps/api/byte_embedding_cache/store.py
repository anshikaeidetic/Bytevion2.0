"""DB-backed persistent L2 for the embedding cache.

:class:`DbEmbeddingStore` implements the engine's ``EmbeddingStore`` protocol against the
``byte_embedding_vectors`` table (content-addressed on ``(provider, model, text_hash)``, no org_id ->
cross-org dedup). The engine treats every L2 call as best-effort and swallows errors, so this store
never has to be perfect: its job is to (1) warm-start L1 at boot from the hottest rows, and (2) read/
write-through opportunistically.

Async/sync bridge
-----------------
The app exposes only an async ``SessionLocal``, but the engine's ``get``/``put`` are synchronous and may
be called from inside the running request loop. To do DB IO safely from those sync methods without ever
touching the request loop's session, this module runs all DB coroutines on a dedicated background event
loop in its own daemon thread, submitting via ``run_coroutine_threadsafe`` with a short timeout. Every
call is wrapped so a failure (timeout, DB error, no loop) degrades to a clean miss / no-op -- exactly
the never-worse contract the engine expects. With ``embed_cache_persist`` off the store is never bound,
so behavior is byte-identical to the pure in-process LRU.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Iterable
from datetime import UTC
from typing import Any

logger = logging.getLogger("byte.embedding_cache.store")

# Hard cap on how long a single best-effort L2 DB call may block the calling (sync) path. The engine
# falls back to recompute on a miss, so a slow store must never stall a real request.
_CALL_TIMEOUT_SECONDS = 2.0

_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _get_loop() -> asyncio.AbstractEventLoop | None:
    """Return the dedicated background event loop, starting its daemon thread on first use.

    Returns None if the loop can't be created; callers then degrade to a no-op."""
    global _loop
    with _loop_lock:
        if _loop is not None and _loop.is_running():
            return _loop
        try:
            loop = asyncio.new_event_loop()
            thread = threading.Thread(target=loop.run_forever, name="byte-embed-l2", daemon=True)
            thread.start()
            _loop = loop
            return _loop
        except Exception:
            logger.debug("embedding L2 background loop failed to start", exc_info=True)
            return None


def _run_sync(coro: Any) -> Any:
    """Run an awaitable on the background loop and return its result, or None on any failure/timeout.

    Best-effort by contract: a misbehaving or slow L2 can never be worse than no L2, so every error path
    here returns None and the engine recomputes."""
    loop = _get_loop()
    if loop is None:
        return None
    try:
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result(timeout=_CALL_TIMEOUT_SECONDS)
    except Exception:
        logger.debug("embedding L2 call failed", exc_info=True)
        return None


class DbEmbeddingStore:
    """Persistent L2 backing store keyed on the content-addressed ``(provider, model, text_hash)`` triple."""

    def get(self, provider: str, model: str, text_hash: str) -> list[float] | None:
        # read_through defaults OFF (shadow): warm-start + write-through stay active, but the hot read
        # path does not consult the DB. Flip BYTE_EMBED_CACHE_READ_THROUGH on to serve L1 misses from L2.
        try:
            from byte_api.config import get_settings

            if not get_settings().embed_cache_read_through:
                return None
        except Exception:
            return None
        return _run_sync(self._get(provider, model, text_hash))

    def put(self, provider: str, model: str, text_hash: str, vector: list[float]) -> None:
        if not text_hash or not vector:
            return
        _run_sync(self._put(provider, model, text_hash, list(vector)))

    def warm(self, top_k: int) -> Iterable[tuple[str, str, str, list[float]]]:
        if top_k <= 0:
            return []
        rows = _run_sync(self._warm(int(top_k)))
        return rows or []

    # ---- async DB bodies (run on the background loop) -------------------------------------------

    async def _get(self, provider: str, model: str, text_hash: str) -> list[float] | None:
        from byte_api.db import SessionLocal
        from byte_api.models import ByteEmbeddingVector
        from sqlalchemy import select, update

        async with SessionLocal() as session:
            row = (
                await session.execute(
                    select(ByteEmbeddingVector.vector_json).where(
                        ByteEmbeddingVector.provider == provider,
                        ByteEmbeddingVector.model == model,
                        ByteEmbeddingVector.text_hash == text_hash,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            vector = _decode_vector(row)
            if vector is None:
                return None
            # Bump recency/frequency so warm() prefers genuinely hot vectors. Best-effort; a failed bump
            # never affects the returned value.
            try:
                await session.execute(
                    update(ByteEmbeddingVector)
                    .where(
                        ByteEmbeddingVector.provider == provider,
                        ByteEmbeddingVector.model == model,
                        ByteEmbeddingVector.text_hash == text_hash,
                    )
                    .values(hit_count=ByteEmbeddingVector.hit_count + 1, last_hit_at=_now())
                )
                await session.commit()
            except Exception:
                await session.rollback()
            return vector

    async def _put(self, provider: str, model: str, text_hash: str, vector: list[float]) -> None:
        from byte_api.db import SessionLocal
        from byte_api.models import ByteEmbeddingVector
        from sqlalchemy import select, update

        payload = json.dumps([float(v) for v in vector])
        dim = len(vector)
        async with SessionLocal() as session:
            try:
                existing = (
                    await session.execute(
                        select(ByteEmbeddingVector.id).where(
                            ByteEmbeddingVector.provider == provider,
                            ByteEmbeddingVector.model == model,
                            ByteEmbeddingVector.text_hash == text_hash,
                        )
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    # Upsert: refresh the vector + bump recency. Keeps a single row per content triple.
                    await session.execute(
                        update(ByteEmbeddingVector)
                        .where(ByteEmbeddingVector.id == existing)
                        .values(
                            vector_json=payload,
                            dim=dim,
                            hit_count=ByteEmbeddingVector.hit_count + 1,
                            last_hit_at=_now(),
                        )
                    )
                else:
                    session.add(
                        ByteEmbeddingVector(
                            provider=provider,
                            model=model,
                            text_hash=text_hash,
                            dim=dim,
                            vector_json=payload,
                            hit_count=1,
                            last_hit_at=_now(),
                        )
                    )
                await session.commit()
            except Exception:
                # A racing insert (unique constraint) or any other write error is swallowed: the L1 write
                # already happened, so the persistent miss is harmless.
                await session.rollback()

    async def _warm(self, top_k: int) -> list[tuple[str, str, str, list[float]]]:
        from byte_api.db import SessionLocal
        from byte_api.models import ByteEmbeddingVector
        from sqlalchemy import select

        async with SessionLocal() as session:
            rows = (
                await session.execute(
                    select(
                        ByteEmbeddingVector.provider,
                        ByteEmbeddingVector.model,
                        ByteEmbeddingVector.text_hash,
                        ByteEmbeddingVector.vector_json,
                    )
                    .order_by(
                        ByteEmbeddingVector.hit_count.desc(),
                        ByteEmbeddingVector.last_hit_at.desc().nullslast(),
                    )
                    .limit(top_k)
                )
            ).all()
        out: list[tuple[str, str, str, list[float]]] = []
        for provider, model, text_hash, vector_json in rows:
            vector = _decode_vector(vector_json)
            if vector is None:
                continue
            out.append((str(provider or ""), str(model or ""), str(text_hash or ""), vector))
        return out


def _decode_vector(raw: Any) -> list[float] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if not isinstance(data, list) or not data:
            return None
        return [float(v) for v in data]
    except Exception:
        return None


def _now():
    from datetime import datetime

    return datetime.now(UTC)


async def install_store_and_warm() -> dict[str, Any]:
    """Bind the persistent L2 and warm-start L1 from the hottest rows. Env-gated; never raises.

    Called from the app lifespan (backgrounded), so it must never delay readiness or propagate an error.
    With ``embed_cache_persist`` off this is a clean no-op and the engine stays the pure in-process LRU."""
    from byte_api.config import get_settings

    from byte_embedding_cache.engine import (
        get_persistent_store,
        set_persistent_store,
        warm_start_from,
    )

    settings = get_settings()
    if not settings.embed_cache_persist:
        return {"status": "disabled", "warm_loaded": 0}
    try:
        set_persistent_store(DbEmbeddingStore())
        store = get_persistent_store()
        loaded = 0
        if store is not None:
            loaded = warm_start_from(store.warm(settings.embed_cache_warm_topk))
        return {"status": "active", "warm_loaded": int(loaded)}
    except Exception:
        logger.debug("embedding L2 install/warm failed", exc_info=True)
        return {"status": "error", "warm_loaded": 0}


__all__ = ["DbEmbeddingStore", "install_store_and_warm"]
