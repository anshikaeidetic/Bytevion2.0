"""One-off entrypoint to pre-warm each org's hottest stable prefixes, run as a scheduled ECS task.

EventBridge Scheduler -> ECS RunTask invokes this hourly (see deploy/aws/cloudformation.yml:
WarmupSchedule). It connects to the production database with the same ``BYTE_DATABASE_URL`` the API
uses, picks each opted-in org's top-N most-frequent stable prefixes from recent ``byte_requests`` rows,
and issues a minimal ``max_tokens=1`` throwaway completion per prefix so the provider's prompt cache has
a warm entry waiting for the first real request of the day. Prints a summary line and exits.

Never-worse contract
--------------------
The job only ever WRITES into caches the org already pays to fill on its first cold request. It is:

* env kill-switched (``BYTE_CACHE_WARMER_ENABLED``) and per-org opt-out
  (``ByteOptimizationSettings.cache_warmer_enabled``);
* OpenAI-compatible only (the collector filters to ``byte_compatible`` / ``byte_reasoning`` adapter
  profiles -- Anthropic's 5-minute TTL makes off-peak warming pointless);
* frequency gated (a prefix must recur at least ``min_occurrences`` times to be a candidate), which is
  the structural amortization floor; a cold org yields zero candidates and the job is a no-op;
* fully best-effort: every per-candidate write is individually try/excepted in the runtime, so a missing
  alias, a model-less embedder, or a provider hiccup degrades that one step and never blocks the others.

No HTTP, no auth surface; a pure offline batch job. Run standalone:
``python /app/apps/api/byte_api/warmup_job.py``.
"""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import UTC
from pathlib import Path
from typing import Any

# Make ``byte_api`` importable no matter the working directory the scheduler launches us from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def run_warmup() -> dict[str, Any]:
    """Open a DB session, pre-warm every opted-in org's top-N stable prefixes, return the summary."""
    from byte_cache_warmer.engine import collect_warmup_candidates, schedule_warmup
    from byte_cache_warmer.runtime import WARMUP_MAX_TOKENS, build_warmup_caller
    from sqlalchemy import select

    from .config import get_settings
    from .db import SessionLocal, init_db

    # NOTE: the org table's model class is ``Organization`` -- the old import of a nonexistent
    # ``ByteOrganization`` made every scheduled run crash at import time (one more way the old
    # warmer was non-functional end-to-end).
    from .models import (
        ByteKVCacheEvent,
        ByteOptimizationSettings,
        ByteRequest,
        ByteWarmPrefix,
        Organization,
    )

    settings = get_settings()

    # Env kill-switch: a single flag fully disables the warmer fleet-wide.
    if not settings.cache_warmer_enabled:
        return {"status": "disabled", "orgs": 0, "issued": 0, "succeeded": 0, "failed": 0}

    await init_db()

    lookback_seconds = settings.cache_warmer_lookback_hours * 3600
    cutoff_epoch = time.time() - lookback_seconds
    cacheable_profiles = {"byte_compatible", "byte_reasoning"}

    orgs_processed = 0
    total_issued = 0
    total_succeeded = 0
    total_failed = 0
    total_candidates = 0

    async with SessionLocal() as session:
        # Per-org opt-out: only orgs whose optimization settings keep the warmer on.
        org_rows = (await session.execute(select(Organization.id))).all()
        for (org_id,) in org_rows:
            opt = (
                await session.execute(
                    select(ByteOptimizationSettings).where(ByteOptimizationSettings.org_id == org_id)
                )
            ).scalar_one_or_none()
            if opt is not None and not bool(opt.cache_warmer_enabled):
                continue

            # Pull this org's recent cacheable requests as plain dicts with exactly the keys the
            # collector reads. ``alias_name`` is the routed (selected) alias the warm probe must target.
            request_rows = (
                await session.execute(
                    select(
                        ByteRequest.id,
                        ByteRequest.selected_alias,
                        ByteRequest.prefix_hash,
                        ByteRequest.adapter_profile,
                        ByteRequest.message_count,
                        ByteRequest.created_at,
                    )
                    .where(
                        ByteRequest.org_id == org_id,
                        ByteRequest.prefix_hash != "",
                        ByteRequest.adapter_profile.in_(cacheable_profiles),
                        ByteRequest.created_at >= _as_naive_dt(cutoff_epoch),
                    )
                    .order_by(ByteRequest.id.desc())
                    .limit(5000)
                )
            ).all()

            recent_requests: list[dict[str, Any]] = []
            for row in request_rows:
                recent_requests.append(
                    {
                        "request_id": int(row.id),
                        "org_id": int(org_id),
                        "alias_name": str(row.selected_alias or ""),
                        "prefix_hash": str(row.prefix_hash or ""),
                        "adapter_profile": str(row.adapter_profile or ""),
                        "created_at_epoch": _dt_to_epoch(row.created_at),
                        "message_count": int(row.message_count or 0),
                    }
                )

            candidates = collect_warmup_candidates(
                recent_requests=recent_requests,
                top_n=settings.cache_warmer_top_n,
            )
            if not candidates:
                continue
            total_candidates += len(candidates)

            # Load each candidate's captured warm-prefix snapshot, the prior provider-cache ledger per
            # alias, AND each candidate alias up front (async DB reads), so the runtime's synchronous
            # callables stay pure in-memory lookups and no two warm tasks ever do concurrent session IO
            # (an AsyncSession is not concurrency-safe). The snapshot is the EXACT outgoing prefix the
            # execute path captured right before the provider call for that prefix_hash.
            snapshot_by_hash = await _load_warm_snapshots(
                session=session,
                org_id=int(org_id),
                candidates=candidates,
                ByteWarmPrefix=ByteWarmPrefix,
            )
            ledger_by_alias = await _load_prior_ledgers(
                session=session,
                org_id=int(org_id),
                candidates=candidates,
                ByteKVCacheEvent=ByteKVCacheEvent,
            )
            alias_by_name = await _resolve_candidate_aliases(
                session=session, org_id=int(org_id), candidates=candidates
            )

            deps = _build_deps(
                session=session,
                org_id=int(org_id),
                settings=settings,
                snapshot_by_hash=snapshot_by_hash,
                ledger_by_alias=ledger_by_alias,
                alias_by_name=alias_by_name,
                ByteKVCacheEvent=ByteKVCacheEvent,
                warm_max_tokens=WARMUP_MAX_TOKENS,
            )
            caller = build_warmup_caller(deps)
            summary = await schedule_warmup(
                candidates, warmup_caller=caller, concurrency=settings.cache_warmer_concurrency
            )
            # The KV-event writes the caller queued are flushed once per org.
            try:
                await session.commit()
            except Exception:
                await session.rollback()

            orgs_processed += 1
            total_issued += int(summary.get("issued") or 0)
            total_succeeded += int(summary.get("succeeded") or 0)
            total_failed += int(summary.get("failed") or 0)

    return {
        "status": "completed",
        "orgs": orgs_processed,
        "candidates": total_candidates,
        "issued": total_issued,
        "succeeded": total_succeeded,
        "failed": total_failed,
    }


async def _load_warm_snapshots(
    *,
    session: Any,
    org_id: int,
    candidates: list[Any],
    ByteWarmPrefix: Any,
) -> dict[str, dict[str, Any]]:
    """Map each candidate ``prefix_hash`` -> its decrypted warm-prefix snapshot (async DB reads).

    The snapshot row was captured on the execute path right before the provider call, so its messages
    slice + tools + ``prompt_cache_key`` are byte-identical to what live traffic sends. A prefix with no
    snapshot row (or an undecodable one) is simply absent from the map, so the runtime's
    ``recent_prefix_snapshot`` returns None and every snapshot-dependent warm step cleanly no-ops."""
    import json

    from sqlalchemy import select

    from .crypto import decrypt_text

    out: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        prefix_hash = str(candidate.prefix_hash)
        alias_name = str(candidate.alias_name)
        if not prefix_hash or not alias_name or prefix_hash in out:
            continue
        row = (
            await session.execute(
                select(ByteWarmPrefix)
                .where(ByteWarmPrefix.org_id == org_id)
                .where(ByteWarmPrefix.alias == alias_name)
                .where(ByteWarmPrefix.prefix_hash == prefix_hash)
                .order_by(ByteWarmPrefix.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            continue
        try:
            data = json.loads(decrypt_text(row.snapshot_cipher))
        except Exception:
            continue
        messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(messages, list) or not messages:
            continue
        tools = data.get("tools") if isinstance(data, dict) else None
        out[prefix_hash] = {
            "prefix_hash": str(row.prefix_hash or ""),
            "prompt_cache_key": str(row.prompt_cache_key or ""),
            "messages": messages,
            "tools": tools if isinstance(tools, list) else [],
            "prefix_tokens": int(row.prefix_tokens or 0),
        }
    return out


async def _load_prior_ledgers(
    *,
    session: Any,
    org_id: int,
    candidates: list[Any],
    ByteKVCacheEvent: Any,
) -> dict[str, dict[str, Any]]:
    """Map each distinct candidate alias -> the latest cross-call provider-cache ledger snapshot.

    Read across BOTH writers (the live plan's policy and the warmer's own events) so back-to-back warm
    passes keep folding into one continuous ledger instead of forking it. Loaded up front (async) so the
    runtime's synchronous ``record_kv_event`` binding stays a pure in-memory fold + ``session.add``."""
    from sqlalchemy import select

    from . import services

    out: dict[str, dict[str, Any]] = {}
    for alias_name in {str(c.alias_name) for c in candidates}:
        if not alias_name:
            continue
        prior = (
            await session.execute(
                select(ByteKVCacheEvent)
                .where(ByteKVCacheEvent.org_id == org_id)
                .where(ByteKVCacheEvent.alias == alias_name)
                .where(ByteKVCacheEvent.policy_slug.in_(("default", "byte_cache_warmer")))
                .order_by(ByteKVCacheEvent.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        out[alias_name] = services._decode_ledger_snapshot(
            getattr(prior, "provider_ledger_json", "") if prior is not None else ""
        )
    return out


async def _resolve_candidate_aliases(*, session: Any, org_id: int, candidates: list[Any]) -> dict[str, Any]:
    """Resolve each distinct candidate alias to its (alias, endpoint) pair up front (async DB reads).

    Returned as a name -> pair map so the runtime's synchronous ``resolve_alias`` is a pure lookup and no
    two warm tasks race on session IO. An alias that no longer resolves is simply absent (provider warm
    no-ops for it)."""
    from . import services

    out: dict[str, Any] = {}
    for alias_name in {str(c.alias_name) for c in candidates}:
        if not alias_name:
            continue
        try:
            out[alias_name] = await services.resolve_alias(session, alias_name, org_id)
        except LookupError:
            continue
    return out


def _build_deps(
    *,
    session: Any,
    org_id: int,
    settings: Any,
    snapshot_by_hash: dict[str, dict[str, Any]],
    ledger_by_alias: dict[str, dict[str, Any]],
    alias_by_name: dict[str, Any],
    ByteKVCacheEvent: Any,
    warm_max_tokens: int,
) -> Any:
    """Bind a :class:`WarmupDeps` for one org. Each callable wraps a real subsystem; the runtime gates
    every write behind its own try/except, so these bindings only need to do the happy-path work and may
    raise freely on a miss."""
    import json

    from byte_cache_warmer.runtime import WarmupDeps
    from byte_kv_cache.provider_plan import empty_ledger_snapshot, update_ledger_snapshot

    from . import native_adapters, services
    from .crypto import decrypt_text

    def resolve_alias(o_id: int, alias_name: str) -> Any:
        # Pure in-memory lookup of the (alias, endpoint) pair resolved up front. None on miss -> provider
        # warm no-ops while the embedding write still runs.
        return alias_by_name.get(alias_name)

    async def warm_completion(
        o_id: int, alias: Any, endpoint: Any, snapshot: dict[str, Any], prompt_cache_key: str
    ) -> dict[str, Any]:
        # Minimal throwaway completion replaying the captured snapshot byte-for-byte: the EXACT leading
        # message slice live traffic sends, the same tools array (when present), and the same final
        # prompt_cache_key the real request carried -- so the provider prefills + caches the exact entry
        # the first real request reads. max_tokens=1 keeps the probe's output cost at the floor.
        payload: dict[str, Any] = {
            "endpoint_url": decrypt_text(endpoint.endpoint_cipher),
            "secret_key": decrypt_text(endpoint.secret_cipher),
            "model_ref": decrypt_text(alias.model_cipher),
            "adapter_profile": services._normalize_native_adapter(endpoint.adapter_profile),
            "messages": list(snapshot.get("messages") or []),
            "max_tokens": warm_max_tokens,
            "stream": False,
        }
        tools = snapshot.get("tools")
        if isinstance(tools, list) and tools:
            payload["tools"] = tools
        if prompt_cache_key:
            payload["prompt_cache_key"] = prompt_cache_key
        result = await native_adapters.complete(payload, settings.request_timeout_seconds)
        return {"finish_reason": getattr(result, "finish_reason", ""), "usage": getattr(result, "usage", {})}

    def recent_prefix_snapshot(o_id: int, alias_name: str, prefix_hash: str) -> dict[str, Any] | None:
        # Pure in-memory lookup of the snapshot loaded up front (see _load_warm_snapshots). None when no
        # snapshot was captured -> every snapshot-dependent warm step cleanly no-ops.
        return snapshot_by_hash.get(prefix_hash)

    def embed_text(text: str) -> list[float] | None:
        from byte_rag.embedder import embed_texts

        vectors = embed_texts([text])
        if not vectors:
            return None
        return vectors[0]

    def record_kv_event(
        o_id: int, alias_name: str, prefix_hash: str, write_tokens: int, ttl_class: str, state: str
    ) -> None:
        # Fold the warm write into the prior cross-call ledger (loaded up front across BOTH the live
        # plan's policy and the warmer's own prior events) so the NEXT live request's provider-cache
        # planner reads a warm, age-reset snapshot instead of a cold fork.
        prior = ledger_by_alias.get(alias_name) or empty_ledger_snapshot()
        next_ledger = update_ledger_snapshot(prior, write_tokens=write_tokens, ttl_class=ttl_class)
        ledger_by_alias[alias_name] = next_ledger
        session.add(
            ByteKVCacheEvent(
                org_id=o_id,
                policy_slug="byte_cache_warmer",
                alias=alias_name,
                surface="byte_warmup",
                prompt_hash=str(prefix_hash or "")[:32],
                total_tokens=write_tokens,
                provider_cache_state="warmed",
                provider_write_tokens=write_tokens,
                provider_ttl_class=ttl_class[:8],
                provider_ledger_json=json.dumps(next_ledger, sort_keys=True),
            )
        )

    def amortized(candidate: dict[str, Any]) -> bool:
        # EV gate: a prefix observed `occurrence_count` times over the lookback predicts that many
        # reads; one warm write (~write_premium of the tokens) repays itself only if the predicted
        # reuse saving clears it. With per-read saving ~ (1 - cache_discount) and write premium well
        # under one read, two predicted reuses already clear the write -> require >= 2. The collector's
        # min_occurrences floor keeps this EV-positive in expectation; a missing/degenerate count fails
        # safe (do not warm) rather than burning a ping on a prefix that won't be reused.
        try:
            reuses = int(candidate.get("occurrence_count") or 0)
        except (TypeError, ValueError):
            reuses = 0
        return reuses >= 2

    class _S:
        max_warm_tokens = settings.cache_warmer_max_warm_tokens

    return WarmupDeps(
        resolve_alias=resolve_alias,
        warm_completion=warm_completion,
        recent_prefix_snapshot=recent_prefix_snapshot,
        embed_text=embed_text,
        record_kv_event=record_kv_event,
        amortized=amortized,
        settings=_S(),
    )


def _as_naive_dt(epoch: float):
    from datetime import datetime

    return datetime.fromtimestamp(epoch, tz=UTC).replace(tzinfo=None)


def _dt_to_epoch(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        # created_at is stored UTC-naive (see _as_naive_dt); stamp UTC before
        # .timestamp() or it would be read as local-tz and skew the cutoff window.
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return float(value.timestamp())
    except Exception:
        return 0.0


def main() -> int:
    summary = asyncio.run(run_warmup())
    # Single grep-able line for CloudWatch; the scheduled task's only output.
    print(f"BYTE_CACHE_WARMUP_DONE {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
