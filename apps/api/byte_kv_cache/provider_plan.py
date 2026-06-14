"""Byte KV Cache Plan — provider-grounded, cross-call cache planner.

The legacy :mod:`byte_kv_cache.engine` ``build_cache_plan`` is a *simulation* of an
internal chunk cache (invented latency/footprint constants); the real provider prompt
cache lived elsewhere and only ever *observed* a hit, never *planned* one. This module
is the planning half: given the target model's real capability flags, the canonical
message list, a stable route key, a pure cross-call ledger snapshot, and the model's
prices, it decides — per provider — *where* to place cache breakpoints, *which* TTL
class to ask for, and *whether emitting is even worth it* once the provider's write
premium is paid.

Three principles hold this module to "never-worse by construction":

* **Per-provider plans.** Anthropic gets up to four ``cache_control`` breakpoints
  (tools / system / stable history) at a per-model token floor (2048 for Opus, else
  1024) plus a TTL class (5-minute default; the 1-hour class only when the ledger's
  observed reuse cadence justifies paying the larger window). OpenAI gets one *stable*
  per-route ``prompt_cache_key`` so auto-prefix routing stops churning. Gemini gets an
  explicit-cache recommendation only when a large stable context clears the floor and
  the ledger predicts enough reuses to amortize a managed cached-content object;
  otherwise it rides the provider's implicit prefix cache.

* **Write-amortization (honesty) gate.** A breakpoint is emitted *only* when the
  expected reads within its TTL cover the provider's write premium — modelled here as
  Anthropic's 1.25x cache-write cost (a 0.25x surcharge over the base input price).
  Below the per-model floor nothing is emitted at all. ``net_savings_est`` subtracts
  the 0.25x write surcharge explicitly, so a write that is never read shows as a net
  loss rather than a phantom saving.

* **Pure compute.** Nothing here touches the database, the network, or wall-clock
  state beyond what the caller passes in. The cross-call ledger is a plain dict shape
  (:func:`empty_ledger_snapshot` / :func:`update_ledger_snapshot`); the parent persists
  it and feeds the snapshot back in. This module only decides.

Everything is dependency-free pure Python and free of external product identifiers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from byte_api.byte_utils import approx_tokens

__all__ = [
    "AMORTIZATION_MARGIN",
    "ANTHROPIC_WRITE_PREMIUM_RATIO",
    "BytePrefixNode",
    "BytePrefixTree",
    "ProviderCacheBreakpoint",
    "ProviderCachePlan",
    "empty_ledger_snapshot",
    "model_cache_floor",
    "plan_provider_cache",
    "update_ledger_snapshot",
]

# Anthropic prices a cache *write* (``cache_creation_input_tokens``) at 1.25x the base
# input token price; a cache *read* is discounted (see ``provider_cached_input_price_ratio``,
# default 0.5x). The 0.25x delta over the base input price is the premium a breakpoint
# must earn back through reads before it is worth emitting. Modelled explicitly here so a
# write that is never read is visibly a net loss, never a phantom saving.
ANTHROPIC_WRITE_PREMIUM_RATIO = 0.25

# A breakpoint is emitted only when expected read savings within the TTL cover the write
# premium itself — i.e. amortized expected reads must be >= ``AMORTIZATION_MARGIN`` x the
# write premium. ``0.25`` mirrors the design's honesty gate: the first paid write must be
# matched by enough discounted reads to make the breakpoint at worst break-even.
AMORTIZATION_MARGIN = ANTHROPIC_WRITE_PREMIUM_RATIO

# Per-model cache floors (tokens). A prefix shorter than the floor is never cacheable on
# that model, so emitting a breakpoint there pays a write for a hint the provider ignores.
_OPUS_CACHE_FLOOR = 2048
_DEFAULT_CACHE_FLOOR = 1024

# Anthropic allows at most four cache breakpoints per request.
_ANTHROPIC_MAX_BREAKPOINTS = 4

# TTL classes. The 5-minute ephemeral window is the default; the 1-hour window costs more
# to provision and is only requested when the ledger's observed read cadence shows reuse
# spread wide enough that the cheaper window would expire between reads.
_TTL_5M = "5m"
_TTL_1H = "1h"
_TTL_5M_SECONDS = 300
_TTL_1H_SECONDS = 3600

# Default cached-input price ratio (a read costs this fraction of the base input price).
# Mirrors ``Settings.provider_cached_input_price_ratio`` (env default 0.5) so this module
# can compute honest savings without importing the settings object; the caller may override
# via ``prices["cached_input_price_ratio"]``.
_DEFAULT_CACHED_INPUT_PRICE_RATIO = 0.5


@dataclass(frozen=True)
class ProviderCacheBreakpoint:
    """One placed cache breakpoint within the canonical message list.

    ``segment`` names the logical region (``tools`` / ``system`` / ``stable_history``);
    ``index`` is the position the segment ends at (provider-specific: the system-block
    index for Anthropic, the message index for stable-history breakpoints); ``tokens`` is
    the approximate token span the breakpoint would make cacheable.
    """

    segment: str
    index: int
    tokens: int

    def model_dump(self) -> dict[str, Any]:
        return {"segment": self.segment, "index": self.index, "tokens": self.tokens}


@dataclass(frozen=True)
class ProviderCachePlan:
    """The provider-grounded cache plan for a single request.

    A plan with ``emit=False`` is the never-worse default: nothing is sent to the provider
    beyond today's behaviour. ``net_savings_est`` is the expected USD saving for *this*
    request after subtracting the 0.25x write premium; it can be negative, which is exactly
    why the amortization gate suppresses emission.
    """

    breakpoints: list[ProviderCacheBreakpoint]
    provider_hint: str
    ttl_class: str
    predicted_reads: float
    predicted_write_tokens: int
    net_savings_est: float
    emit: bool
    reason: str
    cache_key: str = ""
    prefix_tokens: int = 0
    prefix_hash: str = ""
    ttl_seconds: int = 0
    floor_tokens: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)

    def model_dump(self) -> dict[str, Any]:
        return {
            "breakpoints": [bp.model_dump() for bp in self.breakpoints],
            "provider_hint": self.provider_hint,
            "ttl_class": self.ttl_class,
            "predicted_reads": self.predicted_reads,
            "predicted_write_tokens": self.predicted_write_tokens,
            "net_savings_est": self.net_savings_est,
            "emit": self.emit,
            "reason": self.reason,
            "cache_key": self.cache_key,
            "prefix_tokens": self.prefix_tokens,
            "prefix_hash": self.prefix_hash,
            "ttl_seconds": self.ttl_seconds,
            "floor_tokens": self.floor_tokens,
            "metrics": dict(self.metrics),
        }


# --------------------------------------------------------------------------------------
# Cross-call ledger (pure shape + pure update helpers; the parent persists).
# --------------------------------------------------------------------------------------


def empty_ledger_snapshot() -> dict[str, Any]:
    """A cold ledger snapshot for a never-before-seen ``(org, route, prefix-hash)`` key.

    Shape (all the planner reads):

    * ``is_warm`` — whether a paid breakpoint is believed live for this prefix.
    * ``age_s`` — seconds since the breakpoint was (re)written; compared against the TTL.
    * ``ttl_class`` — the TTL class that was last provisioned (``"5m"`` / ``"1h"`` / ``""``).
    * ``observed_reads`` — cache reads seen against this prefix across prior calls.
    * ``observed_write_tokens`` — cumulative cache-write tokens paid for this prefix.
    """

    return {
        "is_warm": False,
        "age_s": 0.0,
        "ttl_class": "",
        "observed_reads": 0,
        "observed_write_tokens": 0,
    }


def update_ledger_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    read_tokens: int = 0,
    write_tokens: int = 0,
    ttl_class: str = "",
    age_s: float | None = None,
) -> dict[str, Any]:
    """Fold one observed outcome into a ledger snapshot and return a *new* dict.

    Pure: it never mutates ``snapshot`` and performs no IO. A request that recorded a
    cache read counts toward ``observed_reads`` and marks the prefix warm; a request that
    paid a write accumulates ``observed_write_tokens`` and resets the prefix age to 0
    (the write just (re)warmed it). The caller persists the returned dict and feeds it
    back as the next ``ledger_snapshot``.
    """

    base = dict(snapshot or empty_ledger_snapshot())
    read_tokens = max(0, int(read_tokens or 0))
    write_tokens = max(0, int(write_tokens or 0))
    observed_reads = int(base.get("observed_reads") or 0) + (1 if read_tokens > 0 else 0)
    observed_write_tokens = int(base.get("observed_write_tokens") or 0) + write_tokens
    next_ttl_class = str(ttl_class or base.get("ttl_class") or "")
    if write_tokens > 0:
        # A fresh write resets the warm window — the prefix is warm and brand new.
        next_age = 0.0
        is_warm = True
    elif read_tokens > 0:
        next_age = float(age_s) if age_s is not None else float(base.get("age_s") or 0.0)
        is_warm = True
    else:
        next_age = float(age_s) if age_s is not None else float(base.get("age_s") or 0.0)
        is_warm = bool(base.get("is_warm"))
    return {
        "is_warm": is_warm,
        "age_s": max(0.0, next_age),
        "ttl_class": next_ttl_class,
        "observed_reads": observed_reads,
        "observed_write_tokens": observed_write_tokens,
    }


# --------------------------------------------------------------------------------------
# Byte prefix tree (radix tree over tokenized stable prefixes) — pure-Python.
# --------------------------------------------------------------------------------------


@dataclass
class BytePrefixNode:
    """One node in :class:`BytePrefixTree`. ``children`` is keyed by the next token id;
    ``hits`` accumulates the reuse weight routed through this node so the longest shared,
    most-reused prefix can be ranked for pinning/warming."""

    token: int = -1
    hits: int = 0
    depth: int = 0
    children: dict[int, BytePrefixNode] = field(default_factory=dict)


class BytePrefixTree:
    """A radix/prefix tree over tokenized stable prefixes for longest-shared-prefix lookup
    and reuse-value ranking. Pure-Python, dependency-free.

    ``insert`` records a prefix and bumps the hit weight along its path; ``longest_prefix``
    returns the depth of the longest stored prefix shared with a query token sequence; and
    :func:`reuse_value` ranks a candidate prefix by ``shared_depth * accumulated_hits`` so
    the planner (or a future warm-pool) can decide which prefixes are worth keeping hot.
    """

    __slots__ = ("root",)

    def __init__(self) -> None:
        self.root = BytePrefixNode(token=-1, hits=0, depth=0)

    def insert(self, tokens: list[int], *, weight: int = 1) -> None:
        node = self.root
        node.hits += max(0, int(weight))
        for depth, token in enumerate(tokens, start=1):
            child = node.children.get(token)
            if child is None:
                child = BytePrefixNode(token=token, hits=0, depth=depth)
                node.children[token] = child
            child.hits += max(0, int(weight))
            node = child

    def longest_prefix(self, tokens: list[int]) -> int:
        node = self.root
        depth = 0
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                break
            node = child
            depth += 1
        return depth

    def prefix_hits(self, tokens: list[int]) -> int:
        """Accumulated reuse weight at the deepest node shared with ``tokens`` (0 if none)."""
        node = self.root
        hits = 0
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                break
            node = child
            hits = child.hits
        return hits

    def reuse_value(self, tokens: list[int]) -> float:
        """Rank a candidate prefix by ``shared_depth * accumulated_hits`` — longer, hotter
        shared prefixes are worth more to pin/warm. 0.0 for an unseen prefix."""
        depth = self.longest_prefix(tokens)
        if depth <= 0:
            return 0.0
        return float(depth) * float(self.prefix_hits(tokens))


# --------------------------------------------------------------------------------------
# Provider classification + token accounting.
# --------------------------------------------------------------------------------------


def model_cache_floor(model_ref: str) -> int:
    """Per-model prompt-cache token floor. Opus models require a 2048-token minimum cached
    prefix; every other cache-capable model uses 1024. A prefix below the floor is not
    cacheable, so the planner emits nothing rather than pay a write for an ignored hint."""
    lowered = str(model_ref or "").lower()
    if "opus" in lowered:
        return _OPUS_CACHE_FLOOR
    return _DEFAULT_CACHE_FLOOR


def _provider_of(capability: dict[str, Any]) -> str:
    """Map a ``model_capability_profile`` dict to one of ``anthropic`` / ``openai`` /
    ``gemini`` / ``none``. Anthropic is the only family with ``cache_control`` breakpoints;
    OpenAI is identified by a stable ``prompt_cache_key``; Gemini is the generative family's
    implicit prefix cache. Order matters — the messages family also reports an implicit
    prefix cache flag in some shapes, so Anthropic and OpenAI are checked first."""
    cap = capability or {}
    if cap.get("supports_prompt_cache_control"):
        return "anthropic"
    if cap.get("supports_prompt_cache_key"):
        return "openai"
    family = str(cap.get("family") or "")
    if family == "generative" or cap.get("supports_implicit_prefix_cache"):
        return "gemini"
    return "none"


def _message_token_count(message: dict[str, Any]) -> int:
    content = message.get("content")
    if isinstance(content, str):
        return approx_tokens(content)
    if isinstance(content, list):
        total = 0
        for item in content:
            if isinstance(item, dict):
                total += approx_tokens(str(item.get("text") or item.get("content") or ""))
            else:
                total += approx_tokens(str(item or ""))
        return total
    return approx_tokens(str(content or ""))


def _segment_tokens(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Split the canonical message list into the cacheable stable regions a provider can
    pin: the tool definitions, the leading system block, and the stable (non-final) history
    turns. The final user turn is always treated as volatile (it changes every call)."""
    system_tokens = 0
    system_count = 0
    history_tokens = 0
    history_count = 0
    last_user_index = -1
    last_history_index = -1
    for index, message in enumerate(messages):
        if str(message.get("role") or "user") == "user":
            last_user_index = index
    for index, message in enumerate(messages):
        role = str(message.get("role") or "user")
        tokens = _message_token_count(message)
        if role == "system":
            system_tokens += tokens
            system_count += 1
        elif index != last_user_index:
            history_tokens += tokens
            history_count += 1
            last_history_index = index
    return {
        "system_tokens": system_tokens,
        "system_count": system_count,
        "history_tokens": history_tokens,
        "history_count": history_count,
        "last_user_index": last_user_index,
        # The stable-history breakpoint must sit on the LAST stable (non-final-user) message.
        # last_user_index-1 is wrong whenever a tool/assistant turn trails the final user turn
        # (agentic flows) — the stable region then extends PAST last_user_index.
        "last_history_index": last_history_index,
    }


def _stable_breakpoint_index(segments: dict[str, Any]) -> int:
    """Message index the stable prefix ends at: the last stable (non-final-user) history
    message when one exists, else the last system block, else the pre-final-user position."""
    last_history = int(segments.get("last_history_index", -1))
    if last_history >= 0:
        return last_history
    system_count = int(segments.get("system_count", 0))
    if system_count > 0:
        return system_count - 1
    return int(segments["last_user_index"]) - 1


def _tools_tokens(prices: dict[str, Any] | None, capability: dict[str, Any], extra: dict[str, Any] | None) -> int:
    """Approximate token cost of the tool/function definitions, when the caller surfaces
    them via ``prices['tools_tokens']`` or ``extra['tools_tokens']``. Tools sit at the very
    front of the prompt and are the highest-value cache segment when present."""
    for source in (extra or {}, prices or {}):
        value = source.get("tools_tokens")
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                return 0
    return 0


def _input_price(prices: dict[str, Any] | None) -> float:
    prices = prices or {}
    for key in ("input_price_per_million", "input_price", "prompt_price_per_million"):
        value = prices.get(key)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                continue
    return 0.0


def _cached_input_price_ratio(prices: dict[str, Any] | None) -> float:
    prices = prices or {}
    value = prices.get("cached_input_price_ratio")
    if value is None:
        return _DEFAULT_CACHED_INPUT_PRICE_RATIO
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return _DEFAULT_CACHED_INPUT_PRICE_RATIO


def _prefix_hash(route_key: str, prefix_tokens: int, segments: dict[str, Any]) -> str:
    seed = f"{route_key}\0{prefix_tokens}\0{segments['system_count']}\0{segments['history_count']}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def _org_of(ledger_snapshot: dict[str, Any] | None, extra: dict[str, Any] | None) -> str:
    for source in (extra or {}, ledger_snapshot or {}):
        org = source.get("org") or source.get("org_id")
        if org:
            return str(org)
    return "0"


# --------------------------------------------------------------------------------------
# Amortization + reuse prediction.
# --------------------------------------------------------------------------------------


def _predict_reads(ledger_snapshot: dict[str, Any] | None) -> float:
    """Predict the number of cache *reads* the breakpoint will earn within its TTL from the
    cross-call ledger. Cold (never observed) predicts 0.0 reads — so a cold one-shot prefix
    never clears the amortization gate, the never-worse default. A warm prefix with observed
    reads predicts at least its prior cadence, plus one for the in-flight request."""
    snap = ledger_snapshot or {}
    observed_reads = max(0, int(snap.get("observed_reads") or 0))
    if observed_reads <= 0 and not bool(snap.get("is_warm")):
        return 0.0
    # A warm prefix that has been read before will, conservatively, be read at least as
    # often again within the window; the in-flight request is the next read.
    return float(observed_reads + 1) if observed_reads > 0 else 1.0


def _ttl_for_cadence(ledger_snapshot: dict[str, Any] | None, predicted_reads: float) -> str:
    """Pick the TTL class. Default is the cheap 5-minute window. The 1-hour window is only
    requested when the ledger shows reads spread wider than the 5-minute window can hold
    (observed age already near/over 5 minutes while reuse continues), so paying for the
    bigger window is justified by the observed cadence rather than guessed."""
    snap = ledger_snapshot or {}
    age_s = float(snap.get("age_s") or 0.0)
    observed_reads = int(snap.get("observed_reads") or 0)
    prior_ttl = str(snap.get("ttl_class") or "")
    if observed_reads >= 2 and age_s >= _TTL_5M_SECONDS * 0.8:
        return _TTL_1H
    if prior_ttl == _TTL_1H and predicted_reads >= 3:
        return _TTL_1H
    return _TTL_5M


def _ttl_seconds(ttl_class: str) -> int:
    return _TTL_1H_SECONDS if ttl_class == _TTL_1H else _TTL_5M_SECONDS


def _amortization(
    *,
    prefix_tokens: int,
    predicted_reads: float,
    input_price: float,
    cached_ratio: float,
) -> dict[str, Any]:
    """Compute the honesty gate. Returns the per-read read saving, the write premium, the
    amortization threshold, ``net_savings_est`` for this request, and whether the expected
    reads cover the premium.

    * read saving per read = ``(1 - cached_ratio) * input_price * prefix_tokens`` (a cache
      read is billed at ``cached_ratio`` of the base input price, so the discount is the
      saving).
    * write premium = ``0.25 * input_price * prefix_tokens`` (the 1.25x cache-write cost
      over the base input price).
    * gate: ``predicted_reads * read_saving >= AMORTIZATION_MARGIN * (input_price * prefix_tokens)``.
    * ``net_savings_est`` = ``predicted_reads * read_saving - write_premium``.
    """
    per_million = prefix_tokens / 1_000_000.0
    base_input_cost = input_price * per_million
    read_saving = max(0.0, (1.0 - cached_ratio)) * base_input_cost
    write_premium = ANTHROPIC_WRITE_PREMIUM_RATIO * base_input_cost
    threshold = AMORTIZATION_MARGIN * base_input_cost
    expected_read_savings = predicted_reads * read_saving
    amortized = expected_read_savings >= threshold
    net_savings_est = expected_read_savings - write_premium
    return {
        "read_saving_per_read": round(read_saving, 10),
        "write_premium": round(write_premium, 10),
        "threshold": round(threshold, 10),
        "expected_read_savings": round(expected_read_savings, 10),
        "amortized": amortized,
        "net_savings_est": round(net_savings_est, 10),
        "base_input_cost": round(base_input_cost, 10),
    }


def _suppressed_plan(
    *,
    provider_hint: str,
    reason: str,
    prefix_tokens: int = 0,
    floor_tokens: int = 0,
    predicted_reads: float = 0.0,
    net_savings_est: float = 0.0,
    cache_key: str = "",
    metrics: dict[str, Any] | None = None,
) -> ProviderCachePlan:
    return ProviderCachePlan(
        breakpoints=[],
        provider_hint=provider_hint,
        ttl_class="",
        predicted_reads=predicted_reads,
        predicted_write_tokens=0,
        net_savings_est=net_savings_est,
        emit=False,
        reason=reason,
        cache_key=cache_key,
        prefix_tokens=prefix_tokens,
        prefix_hash="",
        ttl_seconds=0,
        floor_tokens=floor_tokens,
        metrics=metrics or {},
    )


# --------------------------------------------------------------------------------------
# Per-provider planners.
# --------------------------------------------------------------------------------------


def _plan_anthropic(
    *,
    capability: dict[str, Any],
    messages: list[dict[str, Any]],
    route_key: str,
    ledger_snapshot: dict[str, Any] | None,
    model_ref: str,
    prices: dict[str, Any] | None,
    extra: dict[str, Any] | None,
) -> ProviderCachePlan:
    floor = model_cache_floor(model_ref)
    segments = _segment_tokens(messages)
    tools_tokens = _tools_tokens(prices, capability, extra)
    system_tokens = int(segments["system_tokens"])
    history_tokens = int(segments["history_tokens"])

    # Build candidate breakpoints in front-to-back order: tools, then system, then stable
    # history. Each breakpoint's cacheable span is cumulative (the provider caches the whole
    # prefix up to the breakpoint). Only breakpoints whose *cumulative* prefix clears the
    # per-model floor are kept — zero sub-floor breakpoints, ever.
    breakpoints: list[ProviderCacheBreakpoint] = []
    cumulative = 0
    last_system_index = max(0, int(segments["system_count"]) - 1)
    candidate_specs: list[tuple[str, int, int]] = []
    if tools_tokens > 0:
        candidate_specs.append(("tools", -1, tools_tokens))
    if system_tokens > 0:
        candidate_specs.append(("system", last_system_index, system_tokens))
    if history_tokens > 0:
        candidate_specs.append(("stable_history", _stable_breakpoint_index(segments), history_tokens))
    for segment, index, tokens in candidate_specs:
        cumulative += tokens
        if cumulative >= floor:
            breakpoints.append(ProviderCacheBreakpoint(segment=segment, index=index, tokens=cumulative))
        if len(breakpoints) >= _ANTHROPIC_MAX_BREAKPOINTS:
            break

    prefix_tokens = cumulative if breakpoints else (tools_tokens + system_tokens + history_tokens)
    if not breakpoints:
        return _suppressed_plan(
            provider_hint="anthropic",
            reason="below_model_floor",
            prefix_tokens=prefix_tokens,
            floor_tokens=floor,
            metrics={"segments": segments, "tools_tokens": tools_tokens},
        )

    cacheable_prefix_tokens = breakpoints[-1].tokens
    input_price = _input_price(prices)
    cached_ratio = _cached_input_price_ratio(prices)
    predicted_reads = _predict_reads(ledger_snapshot)
    ttl_class = _ttl_for_cadence(ledger_snapshot, predicted_reads)
    amort = _amortization(
        prefix_tokens=cacheable_prefix_tokens,
        predicted_reads=predicted_reads,
        input_price=input_price,
        cached_ratio=cached_ratio,
    )
    prefix_hash = _prefix_hash(route_key, cacheable_prefix_tokens, segments)
    metrics = {
        "segments": segments,
        "tools_tokens": tools_tokens,
        "breakpoint_count": len(breakpoints),
        **amort,
    }
    # If pricing is unknown we cannot run the honesty gate; fall back to the structural
    # floor check (prefix clears the floor) so behaviour matches today's emit-on-floor.
    pricing_known = input_price > 0.0
    amortized = amort["amortized"] if pricing_known else True
    if not amortized:
        return _suppressed_plan(
            provider_hint="anthropic",
            reason="not_amortized",
            prefix_tokens=cacheable_prefix_tokens,
            floor_tokens=floor,
            predicted_reads=predicted_reads,
            net_savings_est=amort["net_savings_est"],
            metrics=metrics,
        )
    return ProviderCachePlan(
        breakpoints=breakpoints,
        provider_hint="anthropic",
        ttl_class=ttl_class,
        predicted_reads=predicted_reads,
        predicted_write_tokens=cacheable_prefix_tokens,
        net_savings_est=amort["net_savings_est"],
        emit=True,
        reason="amortized" if pricing_known else "floor_cleared_pricing_unknown",
        cache_key="",
        prefix_tokens=cacheable_prefix_tokens,
        prefix_hash=prefix_hash,
        ttl_seconds=_ttl_seconds(ttl_class),
        floor_tokens=floor,
        metrics=metrics,
    )


def _plan_openai(
    *,
    capability: dict[str, Any],
    messages: list[dict[str, Any]],
    route_key: str,
    ledger_snapshot: dict[str, Any] | None,
    model_ref: str,
    prices: dict[str, Any] | None,
    extra: dict[str, Any] | None,
) -> ProviderCachePlan:
    floor = model_cache_floor(model_ref)
    segments = _segment_tokens(messages)
    tools_tokens = _tools_tokens(prices, capability, extra)
    prefix_tokens = tools_tokens + int(segments["system_tokens"]) + int(segments["history_tokens"])
    org = _org_of(ledger_snapshot, extra)
    prefix_hash = _prefix_hash(route_key, prefix_tokens, segments)
    # OpenAI caches automatically on the prefix; Byte's only lever is a *stable* per-route
    # cache key so the provider's auto-prefix routing stops churning between writers. The
    # key is deterministic in (org, route_key, prefix_hash) — identical inputs => identical
    # key across calls.
    cache_key = f"byte_oai_{org}_{route_key}_{prefix_hash}"
    if prefix_tokens < floor:
        # Below the floor the auto-prefix cache will not retain the prefix; still hand back
        # the stable key (cheap, no write premium) but mark emit False so the parent does
        # not attribute savings to it.
        return _suppressed_plan(
            provider_hint="openai",
            reason="below_model_floor",
            prefix_tokens=prefix_tokens,
            floor_tokens=floor,
            cache_key=cache_key,
            metrics={"segments": segments, "tools_tokens": tools_tokens},
        )
    input_price = _input_price(prices)
    cached_ratio = _cached_input_price_ratio(prices)
    predicted_reads = _predict_reads(ledger_snapshot)
    amort = _amortization(
        prefix_tokens=prefix_tokens,
        predicted_reads=max(predicted_reads, 1.0),
        input_price=input_price,
        cached_ratio=cached_ratio,
    )
    # OpenAI auto-prefix caching has no explicit 1.25x write — a stable key is pure upside
    # (it only ever improves the hit rate), so emit is gated on the floor, not amortization.
    # ``net_savings_est`` still reports the discounted-read value for honest accounting.
    metrics = {"segments": segments, "tools_tokens": tools_tokens, **amort}
    return ProviderCachePlan(
        breakpoints=[ProviderCacheBreakpoint(segment="stable_route_key", index=_stable_breakpoint_index(segments), tokens=prefix_tokens)],
        provider_hint="openai",
        ttl_class=_TTL_5M,
        predicted_reads=predicted_reads,
        predicted_write_tokens=0,
        net_savings_est=max(0.0, amort["expected_read_savings"]),
        emit=True,
        reason="stable_route_key",
        cache_key=cache_key,
        prefix_tokens=prefix_tokens,
        prefix_hash=prefix_hash,
        ttl_seconds=_TTL_5M_SECONDS,
        floor_tokens=floor,
        metrics=metrics,
    )


def _plan_gemini(
    *,
    capability: dict[str, Any],
    messages: list[dict[str, Any]],
    route_key: str,
    ledger_snapshot: dict[str, Any] | None,
    model_ref: str,
    prices: dict[str, Any] | None,
    extra: dict[str, Any] | None,
) -> ProviderCachePlan:
    floor = model_cache_floor(model_ref)
    segments = _segment_tokens(messages)
    tools_tokens = _tools_tokens(prices, capability, extra)
    stable_tokens = tools_tokens + int(segments["system_tokens"]) + int(segments["history_tokens"])
    prefix_hash = _prefix_hash(route_key, stable_tokens, segments)
    # Minimum observed reuses before recommending a *managed* explicit cached-content object
    # (creating/refreshing one has overhead, so it only pays off with repeated reuse).
    min_reuses = 2
    try:
        min_reuses = max(1, int((extra or {}).get("gemini_min_reuses") or min_reuses))
    except (TypeError, ValueError):
        min_reuses = 2
    snap = ledger_snapshot or {}
    observed_reads = int(snap.get("observed_reads") or 0)
    predicted_reads = _predict_reads(ledger_snapshot)
    input_price = _input_price(prices)
    cached_ratio = _cached_input_price_ratio(prices)
    amort = _amortization(
        prefix_tokens=stable_tokens,
        predicted_reads=max(predicted_reads, 1.0),
        input_price=input_price,
        cached_ratio=cached_ratio,
    )
    metrics = {"segments": segments, "tools_tokens": tools_tokens, "min_reuses": min_reuses, **amort}
    # Explicit cached-content is recommended only when a large stable context clears the
    # floor AND the ledger already predicts enough reuses to amortize the managed object;
    # otherwise Gemini rides the free implicit prefix cache (never-worse).
    if stable_tokens >= floor and observed_reads >= min_reuses:
        return ProviderCachePlan(
            breakpoints=[ProviderCacheBreakpoint(segment="explicit_cached_content", index=_stable_breakpoint_index(segments), tokens=stable_tokens)],
            provider_hint="gemini_explicit",
            ttl_class=_TTL_1H,
            predicted_reads=predicted_reads,
            predicted_write_tokens=stable_tokens,
            net_savings_est=max(0.0, amort["net_savings_est"]),
            emit=True,
            reason="explicit_cache_recommended",
            cache_key="",
            prefix_tokens=stable_tokens,
            prefix_hash=prefix_hash,
            ttl_seconds=_TTL_1H_SECONDS,
            floor_tokens=floor,
            metrics=metrics,
        )
    return ProviderCachePlan(
        breakpoints=[],
        provider_hint="gemini_implicit",
        ttl_class="",
        predicted_reads=predicted_reads,
        predicted_write_tokens=0,
        net_savings_est=max(0.0, amort["expected_read_savings"]) if stable_tokens >= floor else 0.0,
        emit=False,
        reason="implicit_prefix_cache",
        cache_key="",
        prefix_tokens=stable_tokens,
        prefix_hash=prefix_hash,
        ttl_seconds=0,
        floor_tokens=floor,
        metrics=metrics,
    )


def plan_provider_cache(
    *,
    capability: dict[str, Any],
    messages: list[dict[str, Any]],
    route_key: str,
    ledger_snapshot: dict[str, Any] | None,
    model_ref: str,
    prices: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> ProviderCachePlan:
    """Plan provider prompt-cache placement for one request, branching on the model's real
    capability flags. Returns a :class:`ProviderCachePlan`; ``emit=False`` is the never-worse
    default (no provider cache directive beyond today's behaviour).

    Parameters
    ----------
    capability
        A ``single_model_governor.model_capability_profile`` dict (carries the per-provider
        cache flags this planner branches on).
    messages
        The canonical message list (the same list that will be sent to the provider).
    route_key
        A stable key for the route (org/alias/surface). Used to make the OpenAI cache key
        and the prefix hash deterministic across calls.
    ledger_snapshot
        The cross-call ledger shape from :func:`empty_ledger_snapshot` /
        :func:`update_ledger_snapshot`. Cold => the planner predicts zero reuse and
        suppresses paid breakpoints.
    model_ref
        The target model id (drives the per-model floor — Opus 2048, else 1024).
    prices
        Optional ``{"input_price_per_million": float, "cached_input_price_ratio": float,
        "tools_tokens": int}``. When the input price is unknown the Anthropic planner falls
        back to the structural floor check (today's emit-on-floor behaviour).
    extra
        Optional out-of-band hints (``org`` / ``org_id``, ``tools_tokens``,
        ``gemini_min_reuses``).
    """
    capability = capability or {}
    messages = list(messages or [])
    route_key = str(route_key or "")
    provider = _provider_of(capability)
    if provider == "anthropic":
        return _plan_anthropic(
            capability=capability,
            messages=messages,
            route_key=route_key,
            ledger_snapshot=ledger_snapshot,
            model_ref=model_ref,
            prices=prices,
            extra=extra,
        )
    if provider == "openai":
        return _plan_openai(
            capability=capability,
            messages=messages,
            route_key=route_key,
            ledger_snapshot=ledger_snapshot,
            model_ref=model_ref,
            prices=prices,
            extra=extra,
        )
    if provider == "gemini":
        return _plan_gemini(
            capability=capability,
            messages=messages,
            route_key=route_key,
            ledger_snapshot=ledger_snapshot,
            model_ref=model_ref,
            prices=prices,
            extra=extra,
        )
    return _suppressed_plan(provider_hint="none", reason="provider_cache_unsupported")
