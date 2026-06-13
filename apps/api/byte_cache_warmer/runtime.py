"""Warmup-caller runtime for the Byte Cache Warmer.

The engine (``engine.py``) decides *which* stable prefixes are worth warming and
fans them out with bounded concurrency through ``schedule_warmup``. This module
supplies the other half: the per-candidate *caller* that actually performs the
warmup writes.

The caller is deliberately decoupled from ``byte_api`` (services, models, the DB
session, the native provider client). It speaks only to a small bundle of
injected callables -- :class:`WarmupDeps` -- so it stays unit-testable with plain
fakes and merges cleanly without dragging the whole app graph into import scope.
The integrator binds the real implementations at the job entrypoint.

The warm probe replays a captured snapshot of the EXACT prefix live traffic
sends -- the leading stable message slice, the tools array, and the final
``prompt_cache_key`` the request actually carried -- so the provider cache entry
the probe creates is byte-identical to the one the first real request reads.
(The old runtime synthesized a single concatenated system message under its own
key, which never token-matched live traffic: a paid write nothing ever read.)

Never-worse contract
--------------------
Every action the caller takes is a *write* into a cache the org already pays to
fill on its first cold request of the day. The caller never serves a response,
never reads from a cache to satisfy a caller, and never raises:

* It runs only when the injected ``amortized`` gate says the predicted
  reads-within-TTL repay the cache write. If the gate is False the caller is a
  pure no-op and reports ``skipped_reason="amortization"``.
* It performs up to two independent writes -- a provider prefix warm and an
  embedding pre-warm. Each is wrapped in its own ``try``/``except`` so a failure
  in one (or a missing alias, or a model-less embedder) degrades that one step
  to a no-op and never blocks the other and never propagates.
* It never writes into the semantic ANSWER cache: a prefix is a prompt, not an
  answer, and pre-recording it there could serve prompt text as a billed
  response (the engine additionally refuses zero-completion entries).

This means the worst case of a warmup pass is "we paid one short ``max_tokens=1``
provider call that the amortization ledger already predicted would repay
itself"; it can never make a real request slower or more expensive.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("byte.cache_warmer.runtime")

# The throwaway warmup completion asks for the smallest possible generation so
# the provider prefills (and caches) the stable prefix without paying for output.
WARMUP_MAX_TOKENS = 1

# Stable prefix cache-key prefix. Mirrors the prompt-cache key the live prefix
# engine stamps onto real requests (``byte_pfx_<prefix_hash[:24]>``). Used ONLY
# as the fallback when a snapshot carries no captured key (the captured key is
# authoritative: it is the exact key the live request sent).
_KEY_PREFIX = "byte_pfx_"
_KEY_HASH_LEN = 24


def warmup_cache_key(prefix_hash: str) -> str:
    """Build the fallback provider ``prompt_cache_key`` for a prefix hash.

    Matches the prefix engine's live formatting so a snapshot captured without
    an explicit key still lands on the prefix-keyed entry. When the snapshot
    DOES carry the request's final key, that captured key wins.
    """
    return f"{_KEY_PREFIX}{str(prefix_hash or '')[:_KEY_HASH_LEN]}"


# warm_completion(org_id, alias, endpoint, snapshot, prompt_cache_key) -> usage dict.
# ``snapshot`` is the opaque captured-prefix dict ({"messages", "tools", "prompt_cache_key",
# "prefix_tokens", "prefix_hash"}); the integrator builds the provider payload from it verbatim.
WarmCompletion = Callable[[int, Any, Any, dict[str, Any], str], Awaitable[dict[str, Any]]]
ResolveAlias = Callable[[int, str], Any]
RecentPrefixSnapshot = Callable[[int, str, str], "dict[str, Any] | None"]
EmbedText = Callable[[str], "list[float] | None"]
RecordKvEvent = Callable[[int, str, str, int, str, str], None]
AmortizedGate = Callable[[dict[str, Any]], bool]


@dataclass(slots=True)
class WarmupDeps:
    """Injected dependency bundle for :func:`build_warmup_caller`.

    Every field is a callable (or a settings object) the integrator binds to the
    real subsystem at the warmup-job entrypoint. None of them is imported here so
    the runtime stays decoupled and unit-testable.

    Callables
    ---------
    resolve_alias(org_id, alias_name) -> (alias, endpoint) | None
        Resolve the routed alias + endpoint for this org. Returns ``None`` (or
        raises -- both are tolerated) when the alias no longer exists / is
        disabled; the provider warm step then no-ops while the embedding write
        may still run. The integrator typically wraps
        ``byte_api.services.resolve_alias`` (which raises ``LookupError``) to
        return ``None`` on miss.

    warm_completion(org_id, alias, endpoint, snapshot, prompt_cache_key) -> dict
        Issue the minimal throwaway provider call (``max_tokens=1``) replaying
        the snapshot's exact messages slice + tools, carrying ``prompt_cache_key``
        so the provider prefills and caches the byte-identical entry live
        traffic reads. Returns provider/usage metrics; the caller treats any
        non-raising return as a successful warm. Bound to
        ``byte_api.native_adapters.complete`` with a ``max_tokens=1`` payload.

    recent_prefix_snapshot(org_id, alias_name, prefix_hash) -> dict | None
        Load the captured warm-prefix snapshot for this (org, alias, prefix
        hash) from the durable snapshot row. Returns ``None`` when no snapshot
        was captured, in which case there is nothing byte-identical to warm
        with and every snapshot-dependent step cleanly no-ops.

    embed_text(text) -> list[float] | None
        Embed the prefix text with the local CPU encoder. Returns ``None`` on a
        model-less box (no embedder configured); the embedding write then no-ops.
        Bound to a single-text wrapper over the local embedding helper.

    record_kv_event(org_id, alias_name, prefix_hash, write_tokens, ttl_class, state) -> None
        Persist a KV-cache telemetry event recording the warm write. The
        integrator folds the prior cross-call ledger into the event so the next
        live request's provider-cache planner sees the warm entry.

    amortized(candidate) -> bool
        The never-worse gate. Given the warmup identity
        ``{"org_id", "alias_name", "prefix_hash"}`` it returns True only when the
        provider-plan ledger predicts enough reads-within-TTL to repay the cache
        write. When False the caller does nothing.

    settings
        Free-form settings object (e.g. carrying ``max_warm_tokens``). Optional;
        when it exposes ``max_warm_tokens`` it caps the warm-event token count.
    """

    resolve_alias: ResolveAlias
    warm_completion: WarmCompletion
    recent_prefix_snapshot: RecentPrefixSnapshot
    embed_text: EmbedText
    record_kv_event: RecordKvEvent
    amortized: AmortizedGate
    settings: Any = None


def _max_warm_tokens(settings: Any) -> int:
    """Read ``max_warm_tokens`` off the (optional) settings object, defensively."""
    try:
        value = getattr(settings, "max_warm_tokens", None)
        if value is None:
            return 0
        value = int(value)
        return value if value > 0 else 0
    except Exception:
        return 0


def _snapshot_messages(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """The snapshot's captured message slice, defensively coerced to a list of dicts."""
    messages = snapshot.get("messages")
    if not isinstance(messages, list):
        return []
    return [item for item in messages if isinstance(item, dict)]


def _snapshot_text(snapshot: dict[str, Any]) -> str:
    """Joined text content of the snapshot's messages (for the embedding pre-warm)."""
    parts: list[str] = []
    for message in _snapshot_messages(snapshot):
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return "\n".join(part for part in parts if part).strip()


def _prefix_token_estimate(snapshot: dict[str, Any]) -> int:
    """Token count for the warm KV event: the snapshot's captured count, else the canonical
    chars/4 estimate over its text. Telemetry only; never gates behavior."""
    try:
        captured = int(snapshot.get("prefix_tokens") or 0)
    except (TypeError, ValueError):
        captured = 0
    if captured > 0:
        return captured
    text = _snapshot_text(snapshot)
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def build_warmup_caller(deps: WarmupDeps) -> Callable[[int, str, str], Awaitable[dict[str, Any]]]:
    """Build the async per-candidate warmup caller.

    Returns ``caller(org_id, alias_name, prefix_hash) -> dict`` suitable for
    :func:`byte_cache_warmer.engine.schedule_warmup`'s ``warmup_caller`` slot.

    The caller is gated by ``deps.amortized`` and performs up to two
    independent, individually try/excepted *writes* (it never serves):

    1. Provider prefix warm via ``warm_completion`` replaying the captured
       snapshot (exact messages + tools + the request's final
       ``prompt_cache_key``; ``warmup_cache_key(prefix_hash)`` only when the
       snapshot carries no key), then a warm KV event.
    2. Embedding pre-warm via ``embed_text`` over the snapshot's text.

    Returns a per-candidate result dict::

        {
            "prefix_hash": str,
            "warmed": bool,            # at least one write succeeded
            "provider_warmed": bool,
            "embed_warmed": bool,
            "skipped_reason": str,     # "" when not skipped
        }

    A failure in any step (including a missing alias or a model-less embedder)
    degrades that step to a no-op; the caller still returns and never raises.
    """

    async def caller(org_id: int, alias_name: str, prefix_hash: str, occurrence_count: int = 0) -> dict[str, Any]:
        result: dict[str, Any] = {
            "prefix_hash": prefix_hash,
            "warmed": False,
            "provider_warmed": False,
            "embed_warmed": False,
            "skipped_reason": "",
        }

        candidate = {"org_id": org_id, "alias_name": alias_name, "prefix_hash": prefix_hash, "occurrence_count": occurrence_count}

        # Never-worse gate. If the ledger doesn't predict the write repays
        # itself, do nothing at all. A gate that raises is treated as "do not
        # warm" -- the safe default.
        try:
            if not deps.amortized(candidate):
                result["skipped_reason"] = "amortization"
                return result
        except Exception:
            logger.debug("warmup amortization gate raised for %s/%s", org_id, alias_name, exc_info=True)
            result["skipped_reason"] = "amortization"
            return result

        # Load the captured snapshot once; the provider warm and the embedding
        # pre-warm both key off it. No snapshot means there is nothing
        # byte-identical to warm with, so every snapshot-dependent step no-ops.
        snapshot: dict[str, Any] | None = None
        try:
            snapshot = deps.recent_prefix_snapshot(org_id, alias_name, prefix_hash)
        except Exception:
            logger.debug("warmup snapshot load raised for %s/%s", org_id, alias_name, exc_info=True)
            snapshot = None
        if not isinstance(snapshot, dict) or not _snapshot_messages(snapshot):
            snapshot = None

        # ---- Write 1: provider prefix warm + warm KV event --------------------
        # Skipped (not failed) when the alias can't be resolved or we have no
        # snapshot to replay; the embedding write still gets its chance.
        if snapshot is not None:
            # The captured key is authoritative (it is the exact key the live
            # request sent); the prefix-keyed format is only the fallback.
            cache_key = str(snapshot.get("prompt_cache_key") or "") or warmup_cache_key(prefix_hash)
            try:
                resolved = deps.resolve_alias(org_id, alias_name)
                if resolved:
                    alias, endpoint = resolved
                    await deps.warm_completion(org_id, alias, endpoint, snapshot, cache_key)
                    result["provider_warmed"] = True
                    result["warmed"] = True
                    # Record the warm write as a KV-cache event. Best-effort; a
                    # failure here never undoes the (already-issued) warm.
                    try:
                        write_tokens = _prefix_token_estimate(snapshot)
                        cap = _max_warm_tokens(deps.settings)
                        if cap:
                            write_tokens = min(write_tokens, cap)
                        deps.record_kv_event(org_id, alias_name, prefix_hash, write_tokens, "1h", "warm")
                    except Exception:
                        logger.debug("warmup KV-event record raised for %s/%s", org_id, alias_name, exc_info=True)
            except Exception:
                logger.debug("warmup provider warm raised for %s/%s", org_id, alias_name, exc_info=True)

        # ---- Write 2: embedding pre-warm -------------------------------------
        # A model-less box returns None from embed_text; that is a clean no-op,
        # not a failure. Only a non-empty vector counts as a warmed embedding.
        if snapshot is not None:
            try:
                text = _snapshot_text(snapshot)
                if text:
                    vector = deps.embed_text(text)
                    if vector:
                        result["embed_warmed"] = True
                        result["warmed"] = True
            except Exception:
                logger.debug("warmup embedding pre-warm raised for %s/%s", org_id, alias_name, exc_info=True)

        return result

    return caller


__all__ = ["WARMUP_MAX_TOKENS", "WarmupDeps", "build_warmup_caller", "warmup_cache_key"]
