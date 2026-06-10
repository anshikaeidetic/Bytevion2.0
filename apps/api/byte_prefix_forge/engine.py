"""Byte Prefix Forge engine — prompt physical design for provider caches.

Provider prompt caches bill input at a deep discount (typically 0.1-0.25x) but only for a
byte-identical prefix. That makes the prompt a PHYSICAL layout problem, the same way column order
is a physical layout problem for a columnar database: equal content must serialize to equal bytes
(canonicalization), blocks should be ordered by change frequency (stable preamble first, volatile
suffix last), and any layer that wants to MUTATE already-cached bytes must prove the mutation is
worth more than the cache discount it forfeits.

This module owns three primitives:

  * ``canonicalize_tools`` — a deterministic, semantics-preserving normal form for the tool
    catalog (stable ordering by name, stable key order). Two requests that carry the same tools
    in a different order or with different dict key order produce byte-identical schema blocks,
    so they share the provider's cached prefix instead of cold-starting it.
  * ``mutation_allowed`` — THE single cache-coherence cost model. A prompt-mutating layer
    (compression/distill, session-memory compaction, tool-result paging) passes its predicted
    token savings; the forge compares them against the measured provider-cache discount the
    mutation would forfeit (observed cached tokens x (1 - discount)). Mutations that would cost
    more cache discount than they save are held. This replaces per-layer heuristics with one
    governed decision and ends the compression-versus-prompt-cache fight.
  * ``prefix_affinity_key`` — a stable hash of the forged stable head, stamped on the outbound
    payload so schedulers and provider-side prefix routers can group same-prefix requests inside
    a cache-TTL window.

Measured cache state is fed by ``forge_observe_cached_tokens`` (called from the metrics recorder
with the provider-reported cached token count) and read back as an EWMA per (org, alias) scope.
Cold scopes observe 0 — the cost model then never blocks a mutation, which is byte-for-byte
today's behaviour (never-worse by construction).

House rules: pure functions + a tiny in-process observation registry; no DB, no network, no
byte_api imports; nothing here ever raises on the request path.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

_OBSERVED_CACHED: dict[str, float] = {}
_OBSERVED_CAP = 4096
_EWMA_ALPHA = 0.3


@dataclass(frozen=True)
class ForgePolicy:
    """Resolved per-request forge policy. The mode gates only the forge's NEW behaviours
    (canonicalization, the mutation cost model, affinity stamping); the legacy prefix hint and
    immutability behaviours it absorbed keep their own platform envs."""

    mode: str = "shadow"  # off | shadow | active
    org_enabled: bool = True
    cache_discount: float = 0.1

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled

    def as_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "org_enabled": self.org_enabled, "cache_discount": self.cache_discount}


def _tool_sort_key(tool: Any) -> str:
    if isinstance(tool, dict):
        func = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        return str(func.get("name") or tool.get("name") or json.dumps(tool, sort_keys=True, default=str))
    return str(tool)


def _stable_keys(value: Any) -> Any:
    """Recursively rebuild dicts with sorted key order so downstream serialization is
    byte-stable. Lists keep their order (parameter enums etc. can be order-sensitive)."""
    if isinstance(value, dict):
        return {key: _stable_keys(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, list):
        return [_stable_keys(item) for item in value]
    return value


def canonicalize_tools(tools: list[Any] | None) -> tuple[list[Any], dict[str, Any]]:
    """Deterministic normal form for a tool catalog: tools sorted by name, dict keys sorted
    recursively. Semantics-preserving (providers treat the catalog as a set; JSON object key
    order is meaningless) while making equal catalogs byte-equal across requests and callers.
    Returns (canonical_tools, metrics)."""
    if not tools:
        return list(tools or []), {"status": "empty", "changed": False, "tools": 0}
    try:
        canonical = sorted((_stable_keys(tool) for tool in tools), key=_tool_sort_key)
        changed = canonical != list(tools)
        return canonical, {"status": "canonical", "changed": changed, "tools": len(canonical)}
    except Exception:
        return list(tools), {"status": "error", "changed": False, "tools": len(tools)}


def mutation_allowed(
    *,
    predicted_savings_tokens: int,
    observed_cached_tokens: float,
    cache_discount: float = 0.1,
) -> tuple[bool, str, dict[str, Any]]:
    """The cache-coherence cost model. A mutation of cache-warm bytes forfeits the provider's
    discount on the tokens it currently gets back: forfeit ~= observed_cached x (1 - discount).
    Allow the mutation only when its predicted token savings exceed that forfeit. A cold scope
    (no observed cached tokens) always allows — byte-identical to pre-forge behaviour."""
    forfeit = max(0.0, float(observed_cached_tokens)) * (1.0 - min(1.0, max(0.0, float(cache_discount))))
    allowed = float(predicted_savings_tokens) > forfeit
    detail = {
        "predicted_savings_tokens": int(predicted_savings_tokens),
        "observed_cached_tokens": round(float(observed_cached_tokens), 2),
        "forfeit_token_equivalent": round(forfeit, 2),
    }
    return allowed, ("allowed" if allowed else "held_cache_coherence"), detail


def prefix_affinity_key(messages: list[dict[str, Any]] | None, *, model_ref: str = "", head: int = 4) -> str:
    """Stable hash of the forged stable head (system + leading turns + model), used to group
    same-prefix requests for scheduling and provider-side prefix routing."""
    parts: list[str] = [str(model_ref or "")]
    for message in (messages or [])[: max(1, head)]:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = json.dumps(_stable_keys(content), sort_keys=True, default=str)
        parts.append(f"{message.get('role') or ''}\n{content or ''}")
    return hashlib.sha256("\n␞\n".join(parts).encode("utf-8")).hexdigest()[:32]


def forge_observe_cached_tokens(scope: str, cached_tokens: int) -> None:
    """Fold a provider-reported cached-token count into the per-scope EWMA. Bounded registry;
    eviction is arbitrary-but-safe (an evicted scope just re-learns from zero)."""
    if not scope:
        return
    if scope not in _OBSERVED_CACHED and len(_OBSERVED_CACHED) >= _OBSERVED_CAP:
        _OBSERVED_CACHED.pop(next(iter(_OBSERVED_CACHED)), None)
    previous = _OBSERVED_CACHED.get(scope, 0.0)
    _OBSERVED_CACHED[scope] = (1.0 - _EWMA_ALPHA) * previous + _EWMA_ALPHA * max(0, int(cached_tokens))


def forge_observed_cached_tokens(scope: str) -> float:
    return float(_OBSERVED_CACHED.get(scope, 0.0))


def reset_forge_observations() -> None:
    _OBSERVED_CACHED.clear()
