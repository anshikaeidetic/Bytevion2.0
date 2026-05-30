from __future__ import annotations

import byte_tool_cache.engine as engine
from byte_tool_cache.engine import (
    ToolCacheHit,
    cache_size,
    is_deterministic_tool,
    lookup_tool_result,
    record_tool_result,
    reset_tool_cache,
)


def _fresh() -> None:
    reset_tool_cache()


def test_is_deterministic_tool_allowlisted() -> None:
    assert is_deterministic_tool("calculator") is True
    assert is_deterministic_tool("math.eval") is True
    # Case-insensitive + whitespace-trimmed.
    assert is_deterministic_tool("  Calculator  ") is True


def test_is_deterministic_tool_never_cache() -> None:
    assert is_deterministic_tool("http.fetch") is False
    assert is_deterministic_tool("random") is False
    assert is_deterministic_tool("DATETIME.NOW") is False


def test_is_deterministic_tool_empty_or_none() -> None:
    assert is_deterministic_tool("") is False
    assert is_deterministic_tool(None) is False
    assert is_deterministic_tool("   ") is False


def test_is_deterministic_tool_unknown_not_cached() -> None:
    assert is_deterministic_tool("some.unknown.tool") is False


def test_args_key_deterministic_and_order_independent() -> None:
    k1 = engine._args_key("calculator", {"a": 1, "b": 2})
    k2 = engine._args_key("calculator", {"b": 2, "a": 1})
    assert k1 == k2  # sort_keys makes arg order irrelevant
    assert len(k1) == 64  # sha256 hexdigest


def test_args_key_handles_non_json_default_str() -> None:
    # default=str ensures non-serializable objects don't raise.
    key = engine._args_key("calculator", {"obj": object()})
    assert isinstance(key, str)
    assert len(key) == 64


def test_args_key_differs_by_tool() -> None:
    assert engine._args_key("calculator", {"x": 1}) != engine._args_key("math.eval", {"x": 1})


def test_lookup_non_deterministic_returns_none() -> None:
    _fresh()
    assert lookup_tool_result("http.fetch", {"url": "x"}) is None


def test_record_non_deterministic_is_noop() -> None:
    _fresh()
    record_tool_result("http.fetch", {"url": "x"}, "result")
    assert cache_size() == 0


def test_lookup_miss_returns_none() -> None:
    _fresh()
    assert lookup_tool_result("calculator", {"expr": "1+1"}) is None


def test_record_then_lookup_hit() -> None:
    _fresh()
    record_tool_result("calculator", {"expr": "2+2"}, 4)
    hit = lookup_tool_result("calculator", {"expr": "2+2"})
    assert hit is not None
    assert isinstance(hit, ToolCacheHit)
    assert hit.tool == "calculator"
    assert hit.result == 4
    assert hit.args_key == engine._args_key("calculator", {"expr": "2+2"})


def test_lookup_expired_evicts_and_returns_none() -> None:
    _fresh()
    record_tool_result("calculator", {"expr": "9+9"}, 18)
    assert cache_size() == 1
    # Negative TTL forces age_seconds (>= 0) to exceed it -> expiry path.
    assert lookup_tool_result("calculator", {"expr": "9+9"}, ttl_seconds=-1) is None
    # Entry was popped on expiry.
    assert cache_size() == 0


def test_lookup_within_ttl_moves_to_end() -> None:
    _fresh()
    record_tool_result("calculator", {"expr": "1"}, 1)
    record_tool_result("math.eval", {"expr": "2"}, 2)
    # Access the first-inserted entry; it should move to MRU position.
    assert lookup_tool_result("calculator", {"expr": "1"}) is not None
    last_key = next(reversed(engine._CACHE))
    assert last_key == engine._args_key("calculator", {"expr": "1"})


def test_age_seconds_property_monotonic(monkeypatch) -> None:
    ticks = iter([100.0, 142.5])
    monkeypatch.setattr(engine.time, "monotonic", lambda: next(ticks))
    hit = ToolCacheHit(tool="calculator", args_key="k", result=1, stored_at=engine.time.monotonic())
    # stored_at consumed 100.0; age uses 142.5 -> 42.5
    assert hit.age_seconds == 42.5


def test_record_overwrites_same_key() -> None:
    _fresh()
    record_tool_result("calculator", {"expr": "x"}, "old")
    record_tool_result("calculator", {"expr": "x"}, "new")
    assert cache_size() == 1
    hit = lookup_tool_result("calculator", {"expr": "x"})
    assert hit is not None
    assert hit.result == "new"


def test_eviction_respects_max_entries(monkeypatch) -> None:
    _fresh()
    monkeypatch.setattr(engine, "_MAX_ENTRIES", 2)
    record_tool_result("calculator", {"i": 0}, 0)
    record_tool_result("calculator", {"i": 1}, 1)
    record_tool_result("calculator", {"i": 2}, 2)
    assert cache_size() == 2
    # Oldest (i=0) evicted.
    assert lookup_tool_result("calculator", {"i": 0}) is None
    assert lookup_tool_result("calculator", {"i": 2}) is not None


def test_reset_clears_cache() -> None:
    _fresh()
    record_tool_result("calculator", {"expr": "1"}, 1)
    assert cache_size() == 1
    reset_tool_cache()
    assert cache_size() == 0
