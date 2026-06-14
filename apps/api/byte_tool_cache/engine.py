"""Cache for deterministic tool-call results.

In agentic flows the same tool is repeatedly invoked with the same arguments
across turns -- web fetches against a stable URL, calculator calls with the
same expression, SQL queries with the same parameters, code-sandbox runs of
the same snippet. Caching these by `(org_id, tool_name, args_hash)` is
essentially free correctness-wise for deterministic tools and saves the
round-trip every time the same call is replayed.

Org-scoping (P0): the in-memory cache key always carries the caller's `org_id`
so one tenant can never observe another tenant's cached tool output. A missing
`org_id` defaults to 0 so existing single-tenant callers keep working until the
call-sites are threaded through.

Argument canonicalization: `canonical_args` produces a deterministic JSON
string (sorted keys, normalized number forms, NFC unicode) and, when a tool's
JSON `inputSchema` is supplied, drops args that equal their declared default
and case-folds declared string-enum values. Every step is semantics-preserving:
it only ever MERGES provably-equivalent argument sets, never separates them, so
a cache hit on the canonicalized key is always a hit the raw key would have
produced too (just possibly more of them).

Cacheability policy: MCP tools advertise `annotations`
(readOnlyHint / idempotentHint / destructiveHint / openWorldHint). When
present, `is_cacheable_tool` derives cacheability from them. When absent
(cold start), it falls back to the existing static allowlist so behavior is
identical to before annotations existed -- never worse.

Non-deterministic tools (random number generators, current-time lookups,
realtime data) are excluded from the cache via `is_deterministic_tool`.

Semantic argument matching (never-worse layer): the exact-hash path above only
reuses a cached result when the canonical-args string matches byte-for-byte. A
paraphrased-but-equivalent arg set on a READ-ONLY / idempotent tool (the same
question phrased two ways, the same query with a reworded filter) misses it. The
helpers `embed_tool_args` / `tool_args_cosine` / `rank_tool_candidates` /
`semantic_tool_reuse` add a calibrated, false-reuse-bounded semantic layer that
the parent calls only on an exact MISS. They reuse shipped infra:
`byte_rag.embedder` (optional local int8 ONNX encoder -- returns None on a
model-less box) and the `ReuseCalibrator` from `byte_answer_change.calibration`
(reuse only when the calibrated `Pr(correct | similarity) >= 1 - delta`). The
layer is never-worse by construction: a semantic hit can fire only when the tool
is read-only AND an embedding exists AND a candidate clears the calibrated bound.
A non-read-only tool, a missing embedder, no candidate, or a sub-threshold
similarity all return None, so the exact-match path is untouched and a box with
no embedder behaves byte-for-byte as exact-only (today).
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import unicodedata
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

_DEFAULT_TTL_SECONDS = 60 * 60 * 6  # 6h -- balance freshness vs. reuse
_MAX_ENTRIES = 8192

# Conservative allowlist. Add tools here when you've verified determinism.
# Default: nothing is cached unless explicitly opted in -- safer than the
# inverse because a wrong cache hit on a stateful tool is silent corruption.
_DETERMINISTIC_TOOLS = {
    "math.eval",
    "calculator",
    "search.local",
    "json.transform",
    "regex.match",
    "datetime.parse",
}
# `sandbox.run`, `code.python.exec`, `code.javascript.exec` are NOT in the
# default allowlist because user-supplied code can have non-deterministic
# effects (random, datetime, network). Opt in per deployment by editing this
# set or via the `BYTE_TOOL_CACHE_EXTRA` env var if you trust your sandbox.

# Tools that are explicitly non-deterministic (current time, random, network).
_NEVER_CACHE_TOOLS = {
    "datetime.now",
    "time.now",
    "random",
    "http.fetch",
    "web.search",
    "user.lookup",
    "session.read",
}


@dataclass(slots=True)
class ToolCacheHit:
    tool: str
    args_key: str
    result: Any
    stored_at: float

    @property
    def age_seconds(self) -> float:
        return time.monotonic() - self.stored_at


_CACHE: OrderedDict[str, ToolCacheHit] = OrderedDict()
_LOCK = threading.Lock()


# --- argument canonicalization (JCS RFC 8785-style) ----------------------------------

def _canon_number(value: int | float) -> Any:
    """Collapse equivalent numeric spellings so 1, 1.0 and 1e0 hash identically.

    A float that is exactly an integer (and finite) is folded to that int; this
    is value-preserving because they compare equal in JSON semantics. Bools are
    left untouched (they are a distinct JSON type, not numbers, even though
    Python makes them an int subclass)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            # Not representable as JSON; keep a stable sentinel so it still hashes.
            return f"__nonfinite__:{value!r}"
        if value.is_integer():
            return int(value)
        return value
    return value


def _canon_value(value: Any) -> Any:
    """Recursively NFC-normalize strings, fold equivalent numbers, sort dict keys.

    Returns a structure whose `json.dumps(..., sort_keys=True)` is canonical."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return _canon_number(value)
    if isinstance(value, dict):
        return {str(k): _canon_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_canon_value(v) for v in value]
    return value


def _schema_normalize(args: dict[str, Any], schema: dict[str, Any] | None) -> dict[str, Any]:
    """Apply semantics-preserving, schema-aware normalizations to a top-level
    arg dict: drop keys whose value equals the schema-declared `default`, and
    case-fold values that match a declared string `enum` (case-insensitively).

    Both rules only MERGE arg sets that the tool would treat identically, so a
    hit on the normalized key is always a legitimate hit. When the schema is
    missing or malformed the args are returned untouched."""
    if not isinstance(schema, dict):
        return args
    props = schema.get("properties")
    if not isinstance(props, dict):
        return args
    out: dict[str, Any] = {}
    for key, raw in args.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            out[key] = raw
            continue
        # Drop args that equal their declared default: omitting them is what the
        # tool sees anyway, so {"x": 1} and {} (with default x=1) are one call.
        if "default" in spec and _canon_value(raw) == _canon_value(spec.get("default")):
            continue
        # Case-fold a string value that matches a declared enum member, so the
        # tool's case-insensitive enum acceptance does not fork the cache.
        enum = spec.get("enum")
        if isinstance(raw, str) and isinstance(enum, list):
            folded = {e.casefold(): e for e in enum if isinstance(e, str)}
            match = folded.get(raw.casefold())
            if match is not None:
                out[key] = match
                continue
        out[key] = raw
    return out


def canonical_args(args: Any, schema: dict[str, Any] | None = None) -> str:
    """Return a deterministic canonical JSON string for `args`.

    Deterministic across key order, numeric spelling (1 / 1.0 / 1e0) and unicode
    normalization form (NFC). When a JSON-schema `inputSchema` dict is supplied,
    additionally drops args equal to their declared default and case-folds
    declared string-enum values. Every transform is semantics-preserving -- it
    only merges argument sets the tool treats identically. stdlib only."""
    if isinstance(args, dict):
        normalized = _schema_normalize(args, schema)
        canon = _canon_value(normalized)
    else:
        canon = _canon_value(args)
    return json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


_UNSET = object()


def _args_key(org_id: Any, tool: Any = _UNSET, args: Any = _UNSET, *, schema: dict[str, Any] | None = None) -> str:
    """Org-scoped content hash for a tool call: sha256 over
    f"{org_id}|{tool}|{canonical}". The leading org_id segment guarantees two
    tenants never collide on a shared in-memory key.

    Back-compat: the legacy 2-positional form `_args_key(tool, args)` (no org)
    is still accepted and folds onto org 0, so pre-org call-sites keep producing
    the same key they did before org-scoping was introduced."""
    if args is _UNSET:
        # Legacy shape: (tool, args). Shift and default org to 0.
        tool, args, org_id = org_id, tool, 0
    canonical = canonical_args(args, schema)
    return hashlib.sha256(f"{org_id}|{tool}|{canonical}".encode()).hexdigest()


def is_deterministic_tool(tool: str) -> bool:
    """Return True iff the tool's output is guaranteed by its arguments."""
    name = (tool or "").strip().lower()
    if not name or name in _NEVER_CACHE_TOOLS:
        return False
    return name in _DETERMINISTIC_TOOLS


# --- annotation-driven cacheability policy -------------------------------------------

def tool_is_idempotent(annotations: Any) -> bool:
    """True iff an MCP tool's annotations mark it read-only or idempotent.

    `annotations` is the dict an MCP server advertises per tool
    (readOnlyHint / idempotentHint / ...). A non-dict (or None) yields False:
    absent hints are not a positive idempotency signal on their own."""
    if not isinstance(annotations, dict):
        return False
    return bool(annotations.get("readOnlyHint")) or bool(annotations.get("idempotentHint"))


def is_cacheable_tool(tool: str, annotations: Any = None, policy: Any = None) -> bool:
    """Decide whether a tool's results may be cached.

    Priority:
    1. An explicit per-tool `policy` override (truthy/falsey for this tool name,
       or a callable/dict the parent supplies) wins outright.
    2. If MCP `annotations` are present, derive from the hints:
       cacheable iff (readOnlyHint or idempotentHint) and not
       (destructiveHint or openWorldHint). A destructive or open-world tool is
       never cached regardless of the idempotent hint.
    3. Otherwise (cold start / no annotations): fall back to the existing static
       allowlist via `is_deterministic_tool`, so behavior is byte-for-byte what
       it was before annotations existed. Never worse."""
    # (1) explicit policy override
    decided = _policy_decision(tool, policy)
    if decided is not None:
        return decided
    # (2) hard non-deterministic denylist beats any advertised hint: a web fetch / realtime
    # tool can carry readOnlyHint:true yet its output varies over time, so caching it serves
    # a stale world. Only an explicit operator policy (above) may override this.
    if (tool or "").strip().lower() in _NEVER_CACHE_TOOLS:
        return False
    # (3) annotation-driven
    if isinstance(annotations, dict) and annotations:
        if bool(annotations.get("destructiveHint")) or bool(annotations.get("openWorldHint")):
            return False
        return tool_is_idempotent(annotations)
    # (4) cold-start allowlist fallback == today
    return is_deterministic_tool(tool)


def _policy_decision(tool: str, policy: Any) -> bool | None:
    """Resolve an optional per-tool policy override to True/False, or None when
    the policy does not speak to this tool. Accepts a dict {tool: bool},
    a callable tool->(bool|None), or None."""
    if policy is None:
        return None
    name = (tool or "").strip()
    if isinstance(policy, dict):
        val = policy.get(name)
        if val is None:
            val = policy.get(name.lower())
        return None if val is None else bool(val)
    if callable(policy):
        try:
            val = policy(name)
        except Exception:
            return None
        return None if val is None else bool(val)
    return None


# --- cache read / write --------------------------------------------------------------

def lookup_tool_result(
    tool: str,
    args: Any,
    *,
    org_id: Any = 0,
    schema: dict[str, Any] | None = None,
    ttl_seconds: float = _DEFAULT_TTL_SECONDS,
    cacheable: bool | None = None,
    annotations: Any = None,
    policy: Any = None,
) -> ToolCacheHit | None:
    """Return a live cache hit for (org_id, tool, args) or None.

    `org_id` defaults to 0 so pre-existing single-tenant callers keep working;
    the value is folded into the key so tenants are isolated. `schema` (a tool's
    inputSchema) enables default-drop / enum-fold canonicalization on lookup.
    ``cacheable`` lets a caller that already resolved cacheability (MCP readOnlyHint,
    an org ByteToolPolicy) bypass the static allowlist - without it those tools could
    never hit this tier. When ``cacheable`` is not supplied the gate re-resolves via the
    full ``is_cacheable_tool`` policy (annotations + override), so an annotation-cacheable
    tool is not silently dropped to the static allowlist; with neither annotations nor
    policy this is byte-identical to ``is_deterministic_tool`` (today)."""
    if not (cacheable if cacheable is not None else is_cacheable_tool(tool, annotations, policy)):
        return None
    key = _args_key(org_id, tool, args, schema=schema)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is None:
            return None
        if hit.age_seconds > ttl_seconds:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        # Hand back a copy of the result: the cached object is shared across every tenant hit
        # on this key, so a caller mutating it in place would corrupt the entry org-wide.
        return ToolCacheHit(tool=hit.tool, args_key=hit.args_key, result=deepcopy(hit.result), stored_at=hit.stored_at)


def record_tool_result(
    tool: str,
    args: Any,
    result: Any,
    *,
    org_id: Any = 0,
    schema: dict[str, Any] | None = None,
    cacheable: bool | None = None,
    annotations: Any = None,
    policy: Any = None,
) -> None:
    """Store a tool result under the org-scoped (org_id, tool, args) key.

    `org_id` defaults to 0 (single-tenant back-compat). When ``cacheable`` is not supplied
    the write gate re-resolves via ``is_cacheable_tool`` (annotations + override) rather than
    the static allowlist alone, so the write and read paths agree on cacheability; with
    neither annotations nor policy this is byte-identical to ``is_deterministic_tool``."""
    if not (cacheable if cacheable is not None else is_cacheable_tool(tool, annotations, policy)):
        return
    key = _args_key(org_id, tool, args, schema=schema)
    with _LOCK:
        _CACHE[key] = ToolCacheHit(tool=tool, args_key=key, result=result, stored_at=time.monotonic())
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)


def reset_tool_cache() -> None:
    with _LOCK:
        _CACHE.clear()
    with _COST_LOCK:
        _COST.clear()


def cache_size() -> int:
    with _LOCK:
        return len(_CACHE)


# --- avoided-call $/ms accounting (per-org, per-tool EWMA) ---------------------------

_EWMA_ALPHA = 0.3  # weight on the newest sample; older samples decay geometrically


@dataclass(slots=True)
class _CostEwma:
    latency_ms: float = 0.0
    usd: float = 0.0
    samples: int = 0


_COST: dict[tuple[Any, str], _CostEwma] = {}
_COST_LOCK = threading.Lock()


def _cost_key(org_id: Any, tool: str) -> tuple[Any, str]:
    return (org_id, (tool or "").strip().lower())


def record_tool_cost(org_id: Any, tool: str, latency_ms: float, usd: float = 0.0) -> None:
    """Fold one observed (latency_ms, usd) sample into the per-(org,tool) EWMA.

    Used to estimate the savings credited every time a cache hit avoids a real
    call. The first sample seeds the average exactly; subsequent samples are
    blended with `_EWMA_ALPHA`. Negative samples are clamped to 0. Thread-safe,
    pure in-process."""
    lat = max(0.0, float(latency_ms or 0.0))
    cost = max(0.0, float(usd or 0.0))
    key = _cost_key(org_id, tool)
    with _COST_LOCK:
        cur = _COST.get(key)
        if cur is None:
            # Bounded like _CACHE: evict an arbitrary entry past the cap so multi-tenant
            # growth never runs unbounded.
            if len(_COST) >= 8192:
                _COST.pop(next(iter(_COST)), None)
            _COST[key] = _CostEwma(latency_ms=lat, usd=cost, samples=1)
            return
        cur.latency_ms = (1.0 - _EWMA_ALPHA) * cur.latency_ms + _EWMA_ALPHA * lat
        cur.usd = (1.0 - _EWMA_ALPHA) * cur.usd + _EWMA_ALPHA * cost
        cur.samples += 1


def tool_cost_estimate(org_id: Any, tool: str) -> tuple[float, float]:
    """Return the current (latency_ms, usd) EWMA estimate for (org, tool).

    (0.0, 0.0) when nothing has been recorded yet, so a hit on an untracked tool
    credits zero savings rather than a guess."""
    key = _cost_key(org_id, tool)
    with _COST_LOCK:
        cur = _COST.get(key)
        if cur is None:
            return (0.0, 0.0)
        return (cur.latency_ms, cur.usd)


def reset_tool_cost() -> None:
    with _COST_LOCK:
        _COST.clear()


# --- semantic argument matching (calibrated, false-reuse-bounded) --------------------
#
# These four helpers are PURE and importable in isolation. The parent loads the
# per-(org, tool) candidate vectors from the durable store and calls them; nothing
# here touches the in-memory _CACHE or the DB. Every helper degrades to "no semantic
# hit" (None / [] / 0.0) on the slightest doubt, so adding the layer can only ever
# add hits on read-only tools above the calibrated bound -- never change the exact path.


def embed_tool_args(canonical: str) -> list[float] | None:
    """Embed a canonical-args string via the optional local encoder.

    Returns the dense vector for `canonical`, or `None` when no local embedder is
    available (``BYTE_RAG_EMBEDDER_PATH`` unset, onnxruntime/numpy missing, the
    session can't load, or inference fails). Returning `None` is the signal for the
    caller to degrade to the exact-only path == today. Also returns `None` for an
    empty/blank `canonical` or an empty/zero result vector, so a degenerate embedding
    can never seed a spurious semantic hit.

    The import of ``byte_rag.embedder`` is guarded and lazy so this module stays
    importable on a box without the embedder, and this function never raises."""
    if not isinstance(canonical, str) or not canonical.strip():
        return None
    try:
        from byte_rag import embedder as _embedder  # lazy: optional dependency

        vectors = _embedder.embed_texts([canonical])
    except Exception:
        # Any embedder problem (import, model load, inference) -> degrade to exact-only.
        return None
    if not vectors:
        # None (no model) or [] (nothing embedded) -> no semantic vector available.
        return None
    vec = vectors[0]
    if not vec:
        # An empty input string yields an empty slot; treat as "no embedding".
        return None
    return [float(v) for v in vec]


def tool_args_cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two arg-embedding vectors, clamped to ``[0, 1]``.

    Reuses ``byte_rag.embedder.cosine`` when importable (a stable pure-Python
    implementation), else computes the same value locally so the helper works in
    isolation. Returns ``0.0`` for empty inputs or a length mismatch (the embedder's
    contract), and floors any negative cosine at ``0.0`` -- a sub-orthogonal pair is
    "not similar", and the calibrator's decision band lives well inside ``[0, 1]``,
    so flooring never affects a reuse decision. Never raises."""
    if not a or not b or len(a) != len(b):
        return 0.0
    sim: float
    try:
        from byte_rag import embedder as _embedder  # lazy: optional dependency

        sim = float(_embedder.cosine(a, b))
    except Exception:
        dot = norm_a = norm_b = 0.0
        for x, y in zip(a, b, strict=False):
            fx = float(x)
            fy = float(y)
            dot += fx * fy
            norm_a += fx * fx
            norm_b += fy * fy
        if norm_a <= 0.0 or norm_b <= 0.0:
            return 0.0
        sim = dot / math.sqrt(norm_a * norm_b)
    if sim <= 0.0:
        return 0.0
    return 1.0 if sim > 1.0 else sim


def rank_tool_candidates(
    query_vec: list[float] | None,
    candidates: list[tuple[Any, list[float]]],
    *,
    k: int = 5,
) -> list[tuple[Any, float]]:
    """Rank `candidates` by cosine to `query_vec`, descending; return the top-`k`.

    `candidates` is a list of ``(opaque_key, vector)`` -- the opaque key is whatever
    the parent threads through (a row id, a tuple, the cached result) and is never
    interpreted here. Pure: a plain cosine scan (tool candidate sets are small, so an
    ANN index would not help and the scan is exactly correct). Returns ``[]`` when
    `query_vec` is missing/empty, there are no candidates, or `k <= 0`. The sort is
    stable, so equal-similarity candidates keep their input order (deterministic)."""
    if not query_vec or not candidates or k <= 0:
        return []
    scored = [(key, tool_args_cosine(query_vec, vec)) for key, vec in candidates]
    # Stable descending sort: ties preserve input order (Python sort is stable).
    scored.sort(key=lambda kv: kv[1], reverse=True)
    return scored[:k]


def semantic_tool_reuse(
    query_vec: list[float] | None,
    candidates: list[tuple[Any, list[float]]],
    calibrator: Any,
    *,
    delta: float,
    read_only: bool,
) -> tuple[Any, float] | None:
    """The never-worse semantic-reuse decision for a tool call.

    Returns the best ``(opaque_key, similarity)`` to reuse ONLY when EVERY guard holds:

      * `read_only` is True -- a semantic hit can never fire on a side-effecting tool;
      * `query_vec` is present (the embedder produced a vector) -- otherwise we are on
        the exact-only path == today;
      * there is at least one candidate; and
      * the calibrator accepts the best candidate's similarity:
        ``calibrator.should_reuse(sim, delta=delta, explore=0.0)`` is True. The
        explicit ``explore=0.0`` makes the decision deterministic, and the calibrated
        ``Pr(correct | sim) >= 1 - delta`` rule bounds the expected false-reuse rate by
        `delta`.

    Otherwise returns `None`, so the caller falls back to the exact-match result or a
    miss. A missing/garbage calibrator, or any exception from `should_reuse`, also
    yields `None`. This is what guarantees the semantic layer ONLY adds hits on
    read-only tools above the calibrated bound and never perturbs the exact path."""
    if not read_only or not query_vec or not candidates or calibrator is None:
        return None
    ranked = rank_tool_candidates(query_vec, candidates, k=1)
    if not ranked:
        return None
    best_key, best_sim = ranked[0]
    try:
        accept = bool(calibrator.should_reuse(best_sim, delta=delta, explore=0.0))
    except Exception:
        # A misbehaving calibrator must never manufacture a hit: fall back to exact/miss.
        return None
    if not accept:
        return None
    return (best_key, best_sim)


__all__ = [
    "ToolCacheHit",
    "cache_size",
    "canonical_args",
    "embed_tool_args",
    "is_cacheable_tool",
    "is_deterministic_tool",
    "lookup_tool_result",
    "rank_tool_candidates",
    "record_tool_cost",
    "record_tool_result",
    "reset_tool_cache",
    "reset_tool_cost",
    "semantic_tool_reuse",
    "tool_args_cosine",
    "tool_cost_estimate",
    "tool_is_idempotent",
]
