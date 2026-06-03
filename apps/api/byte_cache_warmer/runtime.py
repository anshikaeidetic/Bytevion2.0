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

Never-worse contract
--------------------
Every action the caller takes is a *write* into a cache the org already pays to
fill on its first cold request of the day. The caller never serves a response,
never reads from a cache to satisfy a caller, and never raises:

* It runs only when the injected ``amortized`` gate says the predicted
  reads-within-TTL repay the cache write. If the gate is False the caller is a
  pure no-op and reports ``skipped_reason="amortization"``.
* It performs up to three independent writes -- a provider prefix warm, a
  semantic pre-record, and an embedding pre-warm. Each is wrapped in its own
  ``try``/``except`` so a failure in one (or a missing alias, or a model-less
  embedder) degrades that one step to a no-op and never blocks the others and
  never propagates.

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
# engine stamps onto real requests (``byte_pfx_<prefix_hash[:24]>``) so the
# warmup write lands on the exact same provider cache entry the first real
# request will read.
_KEY_PREFIX = "byte_pfx_"
_KEY_HASH_LEN = 24


def warmup_cache_key(prefix_hash: str) -> str:
    """Build the provider ``prompt_cache_key`` for a prefix hash.

    Matches ``byte_prefix_engine``'s live formatting exactly so the warmup probe
    and the first real request share one cache entry.
    """
    return f"{_KEY_PREFIX}{str(prefix_hash or '')[:_KEY_HASH_LEN]}"


WarmCompletion = Callable[[int, Any, Any, str, str], Awaitable[dict[str, Any]]]
ResolveAlias = Callable[[int, str], Any]
RecentPrefixText = Callable[[int, str, str], str | None]
RecordSemantic = Callable[[int, str, str, dict[str, Any]], None]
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
        disabled; the provider warm step then no-ops while the other writes may
        still run. The integrator typically wraps ``byte_api.services.resolve_alias``
        (which raises ``LookupError``) to return ``None`` on miss.

    warm_completion(org_id, alias, endpoint, prefix_text, prompt_cache_key) -> dict
        Issue the minimal throwaway provider call (``max_tokens=1``) carrying the
        stable ``prompt_cache_key`` so the provider prefills and caches the
        prefix. Returns provider/usage metrics; the caller treats any non-raising
        return as a successful warm. Bound to ``byte_api.native_adapters.complete``
        with a ``max_tokens=1`` payload.

    recent_prefix_text(org_id, alias_name, prefix_hash) -> str | None
        Reconstruct the stable prefix text for this prefix hash from a durable
        cache row. Returns ``None`` when the text can't be recovered, in which
        case the provider warm and semantic pre-record are skipped (there is
        nothing to warm with) but the embedding step can still no-op cleanly.

    record_semantic(org_id, alias_name, prefix_text, entry) -> None
        Pre-seed the semantic cache with the stable prefix so a semantically
        similar first request can short-circuit. Bound to
        ``byte_semantic_cache.engine.record_semantic_response``.

    embed_text(text) -> list[float] | None
        Embed the prefix text with the local CPU encoder. Returns ``None`` on a
        model-less box (no embedder configured); the embedding write then no-ops.
        Bound to a single-text wrapper over ``byte_rag.embedder.embed_texts``.

    record_kv_event(org_id, alias_name, prefix_hash, write_tokens, ttl_class, state) -> None
        Persist a KV-cache telemetry event recording the warm write. Bound to a
        ``byte_api.models.ByteKVCacheEvent`` writer.

    amortized(candidate) -> bool
        The never-worse gate. Given the warmup identity
        ``{"org_id", "alias_name", "prefix_hash"}`` it returns True only when the
        provider-plan ledger predicts enough reads-within-TTL to repay the cache
        write. When False the caller does nothing. Bound to the
        ``byte_kv_cache.provider_plan`` amortization check.

    settings
        Free-form settings object (e.g. carrying ``max_warm_tokens``). Optional;
        when it exposes ``max_warm_tokens`` it caps the warm-event token count.
    """

    resolve_alias: ResolveAlias
    warm_completion: WarmCompletion
    recent_prefix_text: RecentPrefixText
    record_semantic: RecordSemantic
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


def _prefix_text_token_estimate(prefix_text: str) -> int:
    """Coarse token estimate for the warm KV event (~4 chars/token).

    Telemetry only; never gates behavior, so a rough estimate is fine.
    """
    if not prefix_text:
        return 0
    return max(1, len(prefix_text) // 4)


def build_warmup_caller(deps: WarmupDeps) -> Callable[[int, str, str], Awaitable[dict[str, Any]]]:
    """Build the async per-candidate warmup caller.

    Returns ``caller(org_id, alias_name, prefix_hash) -> dict`` suitable for
    :func:`byte_cache_warmer.engine.schedule_warmup`'s ``warmup_caller`` slot.

    The caller is gated by ``deps.amortized`` and performs up to three
    independent, individually try/excepted *writes* (it never serves):

    1. Provider prefix warm via ``warm_completion`` carrying
       ``prompt_cache_key="byte_pfx_<prefix_hash[:24]>"``, then a warm KV event.
    2. Semantic pre-record via ``record_semantic``.
    3. Embedding pre-warm via ``embed_text``.

    Returns a per-candidate result dict::

        {
            "prefix_hash": str,
            "warmed": bool,            # at least one write succeeded
            "provider_warmed": bool,
            "semantic_warmed": bool,
            "embed_warmed": bool,
            "skipped_reason": str,     # "" when not skipped
        }

    A failure in any step (including a missing alias or a model-less embedder)
    degrades that step to a no-op; the caller still returns and never raises.
    """

    async def caller(org_id: int, alias_name: str, prefix_hash: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "prefix_hash": prefix_hash,
            "warmed": False,
            "provider_warmed": False,
            "semantic_warmed": False,
            "embed_warmed": False,
            "skipped_reason": "",
        }

        candidate = {"org_id": org_id, "alias_name": alias_name, "prefix_hash": prefix_hash}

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

        # Reconstruct the stable prefix text once; the provider warm and the
        # semantic / embedding pre-records all key off it. A missing text means
        # there is nothing to warm with, so every text-dependent step no-ops.
        prefix_text: str | None = None
        try:
            prefix_text = deps.recent_prefix_text(org_id, alias_name, prefix_hash)
        except Exception:
            logger.debug("warmup prefix-text reconstruction raised for %s/%s", org_id, alias_name, exc_info=True)
            prefix_text = None
        if not isinstance(prefix_text, str) or not prefix_text.strip():
            prefix_text = None

        cache_key = warmup_cache_key(prefix_hash)

        # ---- Write 1: provider prefix warm + warm KV event --------------------
        # Skipped (not failed) when the alias can't be resolved or we have no
        # prefix text to send; the remaining writes still get their chance.
        if prefix_text is not None:
            try:
                resolved = deps.resolve_alias(org_id, alias_name)
                if resolved:
                    alias, endpoint = resolved
                    await deps.warm_completion(org_id, alias, endpoint, prefix_text, cache_key)
                    result["provider_warmed"] = True
                    result["warmed"] = True
                    # Record the warm write as a KV-cache event. Best-effort; a
                    # failure here never undoes the (already-issued) warm.
                    try:
                        write_tokens = _prefix_text_token_estimate(prefix_text)
                        cap = _max_warm_tokens(deps.settings)
                        if cap:
                            write_tokens = min(write_tokens, cap)
                        deps.record_kv_event(org_id, alias_name, prefix_hash, write_tokens, "1h", "warm")
                    except Exception:
                        logger.debug("warmup KV-event record raised for %s/%s", org_id, alias_name, exc_info=True)
            except Exception:
                logger.debug("warmup provider warm raised for %s/%s", org_id, alias_name, exc_info=True)

        # ---- Write 2: semantic pre-record ------------------------------------
        if prefix_text is not None:
            try:
                entry = {
                    "prefix_hash": prefix_hash,
                    "prompt_cache_key": cache_key,
                    "source": "byte_cache_warmer",
                }
                deps.record_semantic(org_id, alias_name, prefix_text, entry)
                result["semantic_warmed"] = True
                result["warmed"] = True
            except Exception:
                logger.debug("warmup semantic pre-record raised for %s/%s", org_id, alias_name, exc_info=True)

        # ---- Write 3: embedding pre-warm -------------------------------------
        # A model-less box returns None from embed_text; that is a clean no-op,
        # not a failure. Only a non-empty vector counts as a warmed embedding.
        if prefix_text is not None:
            try:
                vector = deps.embed_text(prefix_text)
                if vector:
                    result["embed_warmed"] = True
                    result["warmed"] = True
            except Exception:
                logger.debug("warmup embedding pre-warm raised for %s/%s", org_id, alias_name, exc_info=True)

        return result

    return caller


__all__ = ["WARMUP_MAX_TOKENS", "WarmupDeps", "build_warmup_caller", "warmup_cache_key"]
