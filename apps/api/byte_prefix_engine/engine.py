from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class PrefixImmutabilityResult:
    status: str
    messages: list[dict[str, Any]]
    stable_message_count: int
    volatile_message_count: int
    stable_tokens: int
    prefix_hash: str
    cache_breakpoint_index: int
    provider_hint: str
    estimated_cache_hit_ratio: float


# --- token counting -------------------------------------------------------


@runtime_checkable
class _Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _count_tokens(text: str, tokenizer: Any | None) -> int:
    """Real-tokenizer token count when a usable encoder is supplied, else the
    char/4 approximation. Never raises: a bad/None tokenizer silently degrades
    to ``_approx_tokens`` so this path is never-worse than today's behaviour."""
    if not text:
        return 0
    if tokenizer is not None:
        try:
            ids = tokenizer.encode(text)
            count = len(ids)
            if count > 0:
                return count
        except Exception:
            pass
    return _approx_tokens(text)


def _stable_fingerprint(messages: list[dict[str, Any]]) -> str:
    parts = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        text = _message_text(msg)
        parts.append(f"{role}:{text}")
    joined = "\n\n".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]


# --- per-model real-token floor + provider breakpoint budget --------------

# Anthropic's prompt-cache minimum cacheable block is 1024 tokens, but the
# Opus tier doubles that floor to 2048. Sending cache_control on a shorter
# block burns the 1.25x write premium for nothing because the provider
# silently ignores the hint below the floor -- so this floor is a never-worse
# safety gate, not a tuning knob.
_DEFAULT_PROMPT_CACHE_FLOOR = 1024
_OPUS_PROMPT_CACHE_FLOOR = 2048

# Anthropic Messages API accepts up to 4 cache_control breakpoints; the
# OpenAI-compatible / generative families key on a single stable prefix
# (one logical breakpoint), so they get 1.
_ANTHROPIC_MAX_BREAKPOINTS = 4
_SINGLE_BREAKPOINT = 1


def _is_opus(model_ref: str) -> bool:
    return "opus" in str(model_ref or "").lower()


def model_prefix_cache_floor(model_ref: str) -> int:
    """Real per-model minimum cacheable prefix size in tokens (Opus 2048, else
    1024). The single authoritative floor consumed by both the hint selector
    and ``plan_breakpoints`` so the two can never disagree."""
    return _OPUS_PROMPT_CACHE_FLOOR if _is_opus(model_ref) else _DEFAULT_PROMPT_CACHE_FLOOR


def provider_max_breakpoints(capability: dict[str, Any] | None) -> int:
    """Maximum number of cache breakpoints the target provider will honour.
    Anthropic (cache_control) allows 4; everyone else collapses to a single
    stable-prefix key. Zero when the provider has no prefix-cache surface."""
    capability = capability or {}
    if capability.get("supports_prompt_cache_control"):
        return _ANTHROPIC_MAX_BREAKPOINTS
    if capability.get("supports_prompt_cache_key") or capability.get("supports_implicit_prefix_cache"):
        return _SINGLE_BREAKPOINT
    return 0


# --- segment roles --------------------------------------------------------

# Roles that carry tool definitions / tool plumbing. These sit at the very
# head of a well-formed request and are byte-stable across a session, so they
# form the first (most valuable) cacheable segment when present.
_TOOL_ROLES = frozenset({"tool", "tools", "tool_use", "tool_result", "function", "developer"})


def _segment_kind_for_role(role: str) -> str:
    if role in _TOOL_ROLES:
        return "tools"
    if role == "system":
        return "system"
    return "stable_history"


# --- segment + breakpoint dataclasses -------------------------------------


@dataclass(frozen=True)
class PrefixSegment:
    kind: str  # "tools" | "system" | "stable_history"
    indices: tuple[int, ...]
    tokens: int

    @property
    def last_index(self) -> int:
        return self.indices[-1] if self.indices else -1


@dataclass(frozen=True)
class PrefixBoundary:
    indices: list[int]
    boundary: int
    tokens: int
    segments: list[PrefixSegment] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "indices": list(self.indices),
            "boundary": self.boundary,
            "tokens": self.tokens,
            "segments": [
                {"kind": s.kind, "indices": list(s.indices), "tokens": s.tokens, "last_index": s.last_index}
                for s in self.segments
            ],
        }


@dataclass(frozen=True)
class PrefixBreakpoint:
    segment_kind: str
    index: int  # message index of the last block in this segment
    cumulative_tokens: int


# --- THE single authoritative stable-prefix definition --------------------


def resolve_prefix_boundary(
    messages: list[dict[str, Any]],
    *,
    capability: dict[str, Any] | None = None,
    tokenizer: Any | None = None,
    turn_threshold: int = 4,
) -> dict[str, Any]:
    """Single source of truth for the stable-prefix region.

    Returns ``{indices, boundary, tokens, segments}`` where ``segments`` is an
    ordered ``[tools, system, stable_history]`` partition of the stable region
    (empty segments are dropped). ``boundary`` is the index of the last stable
    message (-1 when nothing is stable). The governor's ``compile_prompt_module``
    and the prefix engine both consume THIS, ending the two-divergent-definitions
    split (design A3).

    Token counts use the real tokenizer when one is supplied (an object exposing
    ``encode(text) -> list[int]``, e.g. ``byte_api.byte_wordpiece.WordPiece``),
    otherwise the char/4 approximation. Never raises.
    """
    capability = capability or {}
    if not messages:
        return PrefixBoundary(indices=[], boundary=-1, tokens=0, segments=[]).as_dict()

    stable_indexes, _volatile_indexes = classify_message_stability(messages, turn_threshold=turn_threshold)
    stable_set = sorted(stable_indexes)

    # Partition the stable region by role into the three canonical segments,
    # preserving original message order within each.
    buckets: dict[str, list[int]] = {"tools": [], "system": [], "stable_history": []}
    for idx in stable_set:
        role = str(messages[idx].get("role") or "user")
        buckets[_segment_kind_for_role(role)].append(idx)

    segments: list[PrefixSegment] = []
    for kind in ("tools", "system", "stable_history"):
        idxs = buckets[kind]
        if not idxs:
            continue
        text = "\n\n".join(_message_text(messages[i]) for i in idxs)
        segments.append(PrefixSegment(kind=kind, indices=tuple(idxs), tokens=_count_tokens(text, tokenizer)))

    boundary = stable_set[-1] if stable_set else -1
    total_text = "\n\n".join(_message_text(messages[i]) for i in stable_set)
    total_tokens = _count_tokens(total_text, tokenizer)

    return PrefixBoundary(
        indices=stable_set,
        boundary=boundary,
        tokens=total_tokens,
        segments=segments,
    ).as_dict()


def classify_message_stability(
    messages: list[dict[str, Any]],
    *,
    turn_threshold: int = 4,
) -> tuple[list[int], list[int]]:
    stable_indexes: list[int] = []
    volatile_indexes: list[int] = []

    user_assistant_messages = [
        (i, m) for i, m in enumerate(messages) if str(m.get("role") or "") != "system"
    ]

    non_system_total = len(user_assistant_messages)
    position_in_conversation = 0
    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "user")
        if role == "system":
            stable_indexes.append(i)
            continue
        if non_system_total <= 2:
            volatile_indexes.append(i)
        elif position_in_conversation < non_system_total - turn_threshold:
            stable_indexes.append(i)
        else:
            volatile_indexes.append(i)
        position_in_conversation += 1

    return stable_indexes, volatile_indexes


# --- amortization-honest multi-breakpoint planning ------------------------


def plan_breakpoints(
    segments: list[Any],
    *,
    capability: dict[str, Any] | None = None,
    model_ref: str = "",
) -> list[dict[str, Any]]:
    """Place up to ``provider_max`` cache breakpoints, one at the last block of
    each cacheable segment, honouring the real per-model floor (Opus 2048, else
    1024).

    Never-worse by construction:
    * A segment whose own block is below the floor is dropped (its write would
      never be honoured by the provider).
    * A breakpoint is only emitted once the CUMULATIVE prefix up to and
      including that segment has reached the floor (matches how providers cache
      the whole prefix-up-to-a-breakpoint, not the isolated block).
    * If the whole prefix is below the floor -> ``[]`` (emit nothing).
    * If the provider has no breakpoint surface -> ``[]``.

    ``segments`` accepts either ``PrefixSegment`` objects or the plain dicts
    produced by ``resolve_prefix_boundary``.
    """
    norm = _normalize_segments(segments)
    if not norm:
        return []

    max_breakpoints = provider_max_breakpoints(capability)
    if max_breakpoints <= 0:
        return []

    floor = model_prefix_cache_floor(model_ref)

    breakpoints: list[PrefixBreakpoint] = []
    cumulative = 0
    for kind, last_index, seg_tokens in norm:
        cumulative += seg_tokens
        # Drop a segment whose own block can never be cached on its own AND
        # which has not yet lifted the cumulative prefix over the floor.
        if seg_tokens < floor and cumulative < floor:
            continue
        if cumulative < floor:
            continue
        breakpoints.append(PrefixBreakpoint(segment_kind=kind, index=last_index, cumulative_tokens=cumulative))

    if not breakpoints:
        return []

    # Anthropic honours the LAST <=4 breakpoints; keep the deepest ones (they
    # cover the most cumulative tokens) when we exceed the provider budget.
    if len(breakpoints) > max_breakpoints:
        breakpoints = breakpoints[-max_breakpoints:]

    return [
        {"segment_kind": b.segment_kind, "index": b.index, "cumulative_tokens": b.cumulative_tokens}
        for b in breakpoints
    ]


def _normalize_segments(segments: list[Any]) -> list[tuple[str, int, int]]:
    """Coerce ``PrefixSegment`` objects or resolver dicts to
    ``(kind, last_index, tokens)`` tuples, skipping empty/index-less ones."""
    out: list[tuple[str, int, int]] = []
    for seg in segments or []:
        if isinstance(seg, PrefixSegment):
            kind, last_index, tokens = seg.kind, seg.last_index, seg.tokens
        elif isinstance(seg, dict):
            kind = str(seg.get("kind") or "")
            tokens = int(seg.get("tokens") or 0)
            last_index = int(seg.get("last_index")) if seg.get("last_index") is not None else -1
            if last_index < 0:
                idxs = seg.get("indices") or []
                last_index = int(idxs[-1]) if idxs else -1
        else:
            continue
        if last_index < 0:
            continue
        out.append((kind, last_index, tokens))
    return out


# --- lossless content-addressed canonicalization --------------------------


def _canonical_block(message: dict[str, Any]) -> dict[str, Any]:
    """Lossless canonical form of a single message: NFC-normalized text with a
    stable, sorted key set. Preserves the exact (NFC) characters -- this is the
    byte-identity canonicalization, NOT the lossy lowercase/URL-mask used for
    internal cache keys."""
    role = unicodedata.normalize("NFC", str(message.get("role") or "user"))
    text = unicodedata.normalize("NFC", _message_text(message))
    return {"role": role, "text": text}


def canonicalize_prefix(messages_slice: list[dict[str, Any]]) -> tuple[str, str]:
    """Losslessly canonicalize the emitted prefix region for byte-identity.

    Determinism rules:
    * NFC-normalize every role/text (collapses Unicode representation jitter).
    * Merge all system blocks into one deterministically-ordered system block
      placed first (a re-emitted prefix whose system blocks arrive in a
      different order, or split differently, canonicalizes identically).
    * Non-system blocks keep their relative order (conversation order is
      semantic, not jitter).
    * Serialize with a fixed JSON shape + sorted keys + fixed separators, then
      hash the exact emitted bytes.

    Returns ``(canonical_text, prefix_hash)`` where ``prefix_hash`` is content-
    addressed: re-canonicalizing the emitted text yields the same hash
    (the byte-identity invariant the design requires).
    """
    if not messages_slice:
        empty = json.dumps({"v": 1, "blocks": []}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return empty, hashlib.sha256(empty.encode("utf-8")).hexdigest()

    system_texts: list[str] = []
    other_blocks: list[dict[str, Any]] = []
    for msg in messages_slice:
        block = _canonical_block(msg)
        if block["role"] == "system":
            if block["text"]:
                system_texts.append(block["text"])
        else:
            other_blocks.append(block)

    blocks: list[dict[str, Any]] = []
    if system_texts:
        # Deterministic system ordering: sort the merged system fragments so
        # the same set of system instructions always serializes identically,
        # then join with a fixed separator (lossless -- the fragments are all
        # retained, only their order is canonicalized).
        merged_system = "\n\n".join(sorted(system_texts))
        blocks.append({"role": "system", "text": merged_system})
    blocks.extend(other_blocks)

    canonical_text = json.dumps(
        {"v": 1, "blocks": blocks},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    prefix_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()
    return canonical_text, prefix_hash


# --- observed (not estimated) hit ratio -----------------------------------


def observed_prefix_hit_ratio(cached_input_tokens: int, prefix_region_tokens: int) -> float:
    """Fraction of the cacheable prefix the provider ACTUALLY served from cache
    on the last call: ``cache_read_input_tokens / prefix_region_tokens``,
    clamped to [0, 1].

    Replaces the fictional ``estimated_cache_hit_ratio`` (a static coverage
    fraction that reported "high" precisely when the request was missing). 0.0
    when nothing was cached or the prefix region is empty/unknown."""
    try:
        cached = int(cached_input_tokens or 0)
        region = int(prefix_region_tokens or 0)
    except (TypeError, ValueError):
        return 0.0
    if cached <= 0 or region <= 0:
        return 0.0
    return round(min(1.0, cached / region), 4)


# --- back-compatible top-level API ----------------------------------------


def compute_prefix_immutability(
    messages: list[dict[str, Any]],
    *,
    adapter_profile: str = "",
    capability: dict[str, Any] | None = None,
    turn_threshold: int = 4,
    min_stable_tokens: int = 64,
    tokenizer: Any | None = None,
) -> PrefixImmutabilityResult:
    capability = capability or {}
    if not messages:
        return PrefixImmutabilityResult(
            status="empty",
            messages=messages,
            stable_message_count=0,
            volatile_message_count=0,
            stable_tokens=0,
            prefix_hash="",
            cache_breakpoint_index=-1,
            provider_hint="none",
            estimated_cache_hit_ratio=0.0,
        )

    stable_indexes, volatile_indexes = classify_message_stability(
        messages, turn_threshold=turn_threshold,
    )

    stable_messages = [messages[i] for i in stable_indexes]
    stable_text = "\n\n".join(_message_text(m) for m in stable_messages)
    stable_tokens = _count_tokens(stable_text, tokenizer)

    if stable_tokens < min_stable_tokens:
        return PrefixImmutabilityResult(
            status="below_threshold",
            messages=messages,
            stable_message_count=len(stable_indexes),
            volatile_message_count=len(volatile_indexes),
            stable_tokens=stable_tokens,
            prefix_hash=_stable_fingerprint(stable_messages),
            cache_breakpoint_index=-1,
            provider_hint="none",
            estimated_cache_hit_ratio=0.0,
        )

    # Content-addressed hash over the LOSSLESS canonical bytes of the emitted
    # stable region (design A2/C5): prefix_hash == re-hash of outbound bytes.
    _canonical_text, prefix_hash = canonicalize_prefix(stable_messages)
    breakpoint_index = max(stable_indexes) if stable_indexes else -1

    reordered = _freeze_stable_prefix(messages, stable_indexes, volatile_indexes)

    model_ref = str(capability.get("model_ref") or "")
    provider_hint = _select_provider_hint(capability, stable_tokens, model_ref=model_ref)

    total_tokens = _count_tokens("\n\n".join(_message_text(m) for m in messages), tokenizer)
    cache_ratio = min(1.0, stable_tokens / max(1, total_tokens))

    return PrefixImmutabilityResult(
        status="immutable",
        messages=reordered,
        stable_message_count=len(stable_indexes),
        volatile_message_count=len(volatile_indexes),
        stable_tokens=stable_tokens,
        prefix_hash=prefix_hash,
        cache_breakpoint_index=breakpoint_index,
        provider_hint=provider_hint,
        estimated_cache_hit_ratio=round(cache_ratio, 4),
    )


def _freeze_stable_prefix(
    messages: list[dict[str, Any]],
    stable_indexes: list[int],
    volatile_indexes: list[int],
) -> list[dict[str, Any]]:
    stable = [messages[i] for i in sorted(stable_indexes)]
    volatile = [messages[i] for i in sorted(volatile_indexes)]
    return stable + volatile


def _select_provider_hint(capability: dict[str, Any], stable_tokens: int, *, model_ref: str = "") -> str:
    # Use the REAL per-model floor (Opus 2048, else 1024) instead of a flat
    # 1024. Sending cache_control / a cache key on a prefix below the model's
    # floor burns the 1.25x write premium for nothing -- the provider silently
    # ignores the hint, so this is the P0 never-worse fix.
    floor = model_prefix_cache_floor(model_ref)
    if capability.get("supports_prompt_cache_control") and stable_tokens >= floor:
        return "cache_control_ephemeral"
    if capability.get("supports_prompt_cache_key") and stable_tokens >= floor:
        return "prompt_cache_key"
    if capability.get("supports_implicit_prefix_cache"):
        return "implicit_prefix"
    return "none"


def apply_prefix_to_payload(
    payload: dict[str, Any],
    result: PrefixImmutabilityResult,
    capability: dict[str, Any],
) -> dict[str, Any]:
    if result.status != "immutable":
        return dict(payload)

    next_payload = dict(payload)
    next_payload["messages"] = result.messages

    if result.provider_hint == "cache_control_ephemeral":
        next_payload["prompt_cache_enabled"] = True
        # Only compute the boundary when the caller has not already set one.
        # apply_prompt_hints (single_model_governor) sets prompt_cache_boundary
        # from stable_prefix_boundary which is authoritative.  Recomputing it
        # here from a raw system-message count can disagree when the compiled
        # message list has been deduplicated or when system_count is 0
        # (producing max(0, -1) == 0 instead of the correct -1 sentinel).
        if "prompt_cache_boundary" not in payload:
            # The boundary is the LAST system message's index - after the stable reorder
            # system messages may interleave with stable history, so a bare count can
            # land the breakpoint on a non-system message.
            last_system = -1
            for index, message in enumerate(result.messages):
                if str(message.get("role") or "") == "system":
                    last_system = index
            next_payload["prompt_cache_boundary"] = last_system

    elif result.provider_hint == "prompt_cache_key":
        next_payload["prompt_cache_key"] = f"byte_pfx_{result.prefix_hash[:24]}"
        if capability.get("supports_extended_prompt_cache"):
            next_payload["prompt_cache_retention"] = "24h"

    return next_payload


def prefix_immutability_metrics(result: PrefixImmutabilityResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "stable_message_count": result.stable_message_count,
        "volatile_message_count": result.volatile_message_count,
        "stable_tokens": result.stable_tokens,
        "prefix_hash": result.prefix_hash,
        "cache_breakpoint_index": result.cache_breakpoint_index,
        "provider_hint": result.provider_hint,
        "estimated_cache_hit_ratio": result.estimated_cache_hit_ratio,
        # Content-addressed: prefix_hash is the SHA-256 of the lossless
        # canonical emitted bytes, so a consumer can re-hash the outbound
        # prefix and assert byte-identity (design A2/A8/C5).
        "content_addressed_hash": result.prefix_hash,
    }


def provider_cache_plan_metrics(
    result: PrefixImmutabilityResult,
    *,
    capability: dict[str, Any] | None = None,
    breakpoints: list[dict[str, Any]] | None = None,
    cached_input_tokens: int = 0,
) -> dict[str, Any]:
    """Extended, honest prefix-cache metrics: the provider breakpoint set, the
    real per-model token floor, the content-addressed hash, and the OBSERVED
    (not estimated) hit ratio. Superset of ``prefix_immutability_metrics`` --
    additive, so existing consumers keep working."""
    capability = capability or {}
    model_ref = str(capability.get("model_ref") or "")
    base = prefix_immutability_metrics(result)
    bps = list(breakpoints or [])
    base.update(
        {
            "provider_breakpoints": bps,
            "provider_breakpoint_count": len(bps),
            "provider_max_breakpoints": provider_max_breakpoints(capability),
            "real_token_floor": model_prefix_cache_floor(model_ref),
            "observed_prefix_hit_ratio": observed_prefix_hit_ratio(cached_input_tokens, result.stable_tokens),
        }
    )
    return base


__all__ = [
    "PrefixBoundary",
    "PrefixBreakpoint",
    "PrefixImmutabilityResult",
    "PrefixSegment",
    "apply_prefix_to_payload",
    "canonicalize_prefix",
    "classify_message_stability",
    "compute_prefix_immutability",
    "model_prefix_cache_floor",
    "observed_prefix_hit_ratio",
    "plan_breakpoints",
    "prefix_immutability_metrics",
    "provider_cache_plan_metrics",
    "provider_max_breakpoints",
    "resolve_prefix_boundary",
]
