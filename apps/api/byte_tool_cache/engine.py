"""Cache for deterministic tool-call results.

In agentic flows the same tool is repeatedly invoked with the same arguments
across turns -- web fetches against a stable URL, calculator calls with the
same expression, SQL queries with the same parameters, code-sandbox runs of
the same snippet. Caching these by `(tool_name, args_hash)` is essentially
free correctness-wise for deterministic tools and saves the round-trip every
time the same call is replayed.

Non-deterministic tools (random number generators, current-time lookups,
realtime data) are excluded from the cache via `is_deterministic_tool`.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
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


def _args_key(tool: str, args: Any) -> str:
    canonical = json.dumps(args, sort_keys=True, default=str)
    return hashlib.sha256(f"{tool}|{canonical}".encode()).hexdigest()


def is_deterministic_tool(tool: str) -> bool:
    """Return True iff the tool's output is guaranteed by its arguments."""
    name = (tool or "").strip().lower()
    if not name or name in _NEVER_CACHE_TOOLS:
        return False
    return name in _DETERMINISTIC_TOOLS


def lookup_tool_result(tool: str, args: Any, *, ttl_seconds: float = _DEFAULT_TTL_SECONDS) -> ToolCacheHit | None:
    if not is_deterministic_tool(tool):
        return None
    key = _args_key(tool, args)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is None:
            return None
        if hit.age_seconds > ttl_seconds:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        return hit


def record_tool_result(tool: str, args: Any, result: Any) -> None:
    if not is_deterministic_tool(tool):
        return
    key = _args_key(tool, args)
    with _LOCK:
        _CACHE[key] = ToolCacheHit(tool=tool, args_key=key, result=result, stored_at=time.monotonic())
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)


def reset_tool_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def cache_size() -> int:
    with _LOCK:
        return len(_CACHE)


__all__ = [
    "ToolCacheHit",
    "cache_size",
    "is_deterministic_tool",
    "lookup_tool_result",
    "record_tool_result",
    "reset_tool_cache",
]
