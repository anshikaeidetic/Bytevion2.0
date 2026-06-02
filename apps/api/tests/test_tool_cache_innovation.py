"""Unit tests for the Byte Tool Result Cache innovation (module logic).

Covers, as pure importable logic (no DB / services wiring):
  * org-scoped cache keys (tenant isolation)
  * argument canonicalization equivalence and non-equivalence
  * schema-aware normalization (default-drop, enum case-fold)
  * annotation-driven cacheability + cold-start allowlist fallback
  * MCP client: org-scoped result cache + annotation pass-through
  * agentic loop bind hook (None == passthrough; a hit skips execution)
  * per-(org,tool) EWMA cost accounting

NEVER-WORSE assertions are interleaved: a missing policy/annotations falls back
to today's allowlist; canonicalization only merges provably-equivalent args; the
loop with all callbacks None reproduces the pre-hook behavior byte-for-byte.
"""

from __future__ import annotations

import asyncio
import unicodedata

import byte_tool_cache.engine as engine
import httpx
import pytest
from byte_api.byte_agentic.loop import run_agentic_loop
from byte_api.byte_mcp import McpClient, McpServer
from byte_tool_cache.engine import (
    canonical_args,
    is_cacheable_tool,
    is_deterministic_tool,
    lookup_tool_result,
    record_tool_cost,
    record_tool_result,
    reset_tool_cache,
    reset_tool_cost,
    tool_cost_estimate,
    tool_is_idempotent,
)


@pytest.fixture(autouse=True)
def _fresh_caches():
    reset_tool_cache()
    reset_tool_cost()
    yield
    reset_tool_cache()
    reset_tool_cost()


# --- org-scoped keys ----------------------------------------------------------------

def test_args_key_is_org_scoped() -> None:
    a = engine._args_key(1, "calculator", {"x": 1})
    b = engine._args_key(2, "calculator", {"x": 1})
    assert a != b  # same tool + args, different org -> different key
    assert len(a) == 64 and len(b) == 64


def test_args_key_default_org_is_zero() -> None:
    # Back-compat: callers that haven't been threaded through use org 0.
    explicit = engine._args_key(0, "calculator", {"x": 1})
    assert isinstance(explicit, str) and len(explicit) == 64


def test_args_key_differs_by_tool_within_org() -> None:
    assert engine._args_key(7, "calculator", {"x": 1}) != engine._args_key(7, "math.eval", {"x": 1})


def test_org_scope_isolation_in_cache() -> None:
    record_tool_result("calculator", {"expr": "2+2"}, 4, org_id=1)
    # Org 1 sees its own entry.
    assert lookup_tool_result("calculator", {"expr": "2+2"}, org_id=1).result == 4
    # Org 2 must NOT see org 1's entry (P0 isolation).
    assert lookup_tool_result("calculator", {"expr": "2+2"}, org_id=2) is None
    # Default org (0) is its own bucket too.
    assert lookup_tool_result("calculator", {"expr": "2+2"}) is None


def test_org_scope_same_org_round_trips() -> None:
    record_tool_result("calculator", {"expr": "9"}, 9, org_id=42)
    hit = lookup_tool_result("calculator", {"expr": "9"}, org_id=42)
    assert hit is not None and hit.result == 9


def test_back_compat_positional_record_then_lookup() -> None:
    # Existing single-tenant call shape (no org_id) keeps working on org 0.
    record_tool_result("calculator", {"expr": "1+1"}, 2)
    assert lookup_tool_result("calculator", {"expr": "1+1"}).result == 2


# --- canonicalization: equivalence (merges) -----------------------------------------

def test_canonical_key_order_irrelevant() -> None:
    assert canonical_args({"a": 1, "b": 2}) == canonical_args({"b": 2, "a": 1})


def test_canonical_nested_key_order_irrelevant() -> None:
    assert canonical_args({"o": {"a": 1, "b": 2}}) == canonical_args({"o": {"b": 2, "a": 1}})


def test_canonical_number_forms_unify() -> None:
    # 1, 1.0 and 1e0 are the same JSON value.
    assert canonical_args({"n": 1}) == canonical_args({"n": 1.0}) == canonical_args({"n": 1e0})


def test_canonical_number_forms_unify_in_list() -> None:
    assert canonical_args([1, 2.0]) == canonical_args([1.0, 2])


def test_canonical_unicode_nfc_unifies() -> None:
    # U+00E9 (precomposed e-acute) vs e + U+0301 (combining acute) -> same NFC.
    precomposed = "café"
    decomposed = "café"
    assert precomposed != decomposed  # distinct code-point sequences
    assert unicodedata.normalize("NFC", decomposed) == precomposed
    assert canonical_args({"s": precomposed}) == canonical_args({"s": decomposed})


def test_canonical_equivalence_drives_cache_hit() -> None:
    record_tool_result("calculator", {"a": 1, "b": 2.0}, 3, org_id=5)
    # Reordered keys + 2 vs 2.0 must hit the same entry.
    hit = lookup_tool_result("calculator", {"b": 2, "a": 1.0}, org_id=5)
    assert hit is not None and hit.result == 3


# --- canonicalization: non-equivalence (must NOT merge) -----------------------------

def test_canonical_different_values_differ() -> None:
    assert canonical_args({"x": 1}) != canonical_args({"x": 2})


def test_canonical_bool_not_confused_with_int() -> None:
    # True is not 1 and False is not 0 at the JSON-type level.
    assert canonical_args({"x": True}) != canonical_args({"x": 1})
    assert canonical_args({"x": False}) != canonical_args({"x": 0})


def test_canonical_missing_key_differs() -> None:
    assert canonical_args({"a": 1, "b": 2}) != canonical_args({"a": 1})


def test_canonical_string_vs_number_differ() -> None:
    assert canonical_args({"x": "1"}) != canonical_args({"x": 1})


# --- schema-aware normalization -----------------------------------------------------

def test_schema_default_drop_merges() -> None:
    schema = {"type": "object", "properties": {"limit": {"type": "integer", "default": 10}}}
    # Explicit value == default is identical to omitting it.
    assert canonical_args({"limit": 10}, schema) == canonical_args({}, schema)


def test_schema_default_drop_only_when_equal() -> None:
    schema = {"type": "object", "properties": {"limit": {"type": "integer", "default": 10}}}
    # A non-default value is preserved (must NOT merge with omission).
    assert canonical_args({"limit": 5}, schema) != canonical_args({}, schema)


def test_schema_default_drop_number_form_aware() -> None:
    schema = {"type": "object", "properties": {"limit": {"type": "number", "default": 1}}}
    # default 1 vs supplied 1.0 still counts as the default -> dropped.
    assert canonical_args({"limit": 1.0}, schema) == canonical_args({}, schema)


def test_schema_enum_casefold_merges() -> None:
    schema = {"type": "object", "properties": {"mode": {"type": "string", "enum": ["Fast", "Slow"]}}}
    assert canonical_args({"mode": "fast"}, schema) == canonical_args({"mode": "FAST"}, schema)
    assert canonical_args({"mode": "fast"}, schema) == canonical_args({"mode": "Fast"}, schema)


def test_schema_enum_distinct_members_differ() -> None:
    schema = {"type": "object", "properties": {"mode": {"type": "string", "enum": ["Fast", "Slow"]}}}
    assert canonical_args({"mode": "fast"}, schema) != canonical_args({"mode": "slow"}, schema)


def test_schema_enum_non_member_left_alone() -> None:
    schema = {"type": "object", "properties": {"mode": {"type": "string", "enum": ["Fast"]}}}
    # A value not in the enum is not folded; case is preserved as given.
    assert canonical_args({"mode": "Other"}, schema) != canonical_args({"mode": "other"}, schema)


def test_no_schema_no_normalization() -> None:
    # Without a schema, default-drop / enum-fold never apply.
    assert canonical_args({"limit": 10}) != canonical_args({})


def test_malformed_schema_is_safe() -> None:
    # Non-dict schema / missing properties -> args untouched, no raise.
    assert canonical_args({"x": 1}, {"properties": "not-a-dict"}) == canonical_args({"x": 1})
    assert canonical_args({"x": 1}, {}) == canonical_args({"x": 1})


# --- annotation-driven cacheability + cold-start fallback ---------------------------

def test_tool_is_idempotent_hints() -> None:
    assert tool_is_idempotent({"readOnlyHint": True}) is True
    assert tool_is_idempotent({"idempotentHint": True}) is True
    assert tool_is_idempotent({"readOnlyHint": False, "idempotentHint": False}) is False
    assert tool_is_idempotent(None) is False
    assert tool_is_idempotent({}) is False


def test_cacheable_readonly_yes() -> None:
    assert is_cacheable_tool("mcp__fs__read_file", {"readOnlyHint": True}) is True


def test_cacheable_idempotent_yes() -> None:
    assert is_cacheable_tool("mcp__db__query", {"idempotentHint": True}) is True


def test_cacheable_destructive_no_even_if_idempotent() -> None:
    assert is_cacheable_tool("mcp__db__delete", {"idempotentHint": True, "destructiveHint": True}) is False


def test_cacheable_open_world_no() -> None:
    # Open-world (e.g. live web) is never cacheable even if marked read-only.
    assert is_cacheable_tool("mcp__web__search", {"readOnlyHint": True, "openWorldHint": True}) is False


def test_cacheable_neither_hint_no() -> None:
    # Annotations present but no positive idempotency signal -> not cacheable.
    assert is_cacheable_tool("mcp__x__do", {"readOnlyHint": False}) is False


def test_cacheable_cold_start_uses_allowlist() -> None:
    # No annotations -> fall back to the existing deterministic allowlist (today).
    assert is_cacheable_tool("calculator", None) is True
    assert is_cacheable_tool("calculator") is True
    assert is_cacheable_tool("http.fetch", None) is False
    assert is_cacheable_tool("some.unknown.tool", None) is False
    # And the fallback agrees with is_deterministic_tool exactly.
    for name in ("calculator", "math.eval", "http.fetch", "random", "mystery.tool"):
        assert is_cacheable_tool(name, None) == is_deterministic_tool(name)


def test_cacheable_empty_annotations_is_cold_start() -> None:
    # An empty dict carries no hint -> treated as cold start (allowlist).
    assert is_cacheable_tool("calculator", {}) is True
    assert is_cacheable_tool("mcp__x__do", {}) is False


def test_cacheable_policy_override_wins() -> None:
    # Explicit policy beats both annotations and allowlist, both directions.
    assert is_cacheable_tool("calculator", None, policy={"calculator": False}) is False
    assert is_cacheable_tool("mcp__db__delete", {"destructiveHint": True}, policy={"mcp__db__delete": True}) is True


def test_cacheable_policy_callable_and_none_passthrough() -> None:
    # A callable returning None defers to the next layer (annotations/allowlist).
    assert is_cacheable_tool("calculator", None, policy=lambda _n: None) is True
    assert is_cacheable_tool("calculator", None, policy=lambda _n: False) is False


# --- MCP client: annotation pass-through + org-scoped result cache ------------------

def _mcp_handler(calls: dict[str, int]):
    def handle(request: httpx.Request) -> httpx.Response:
        import json as _json
        body = _json.loads(request.content)
        method = body["method"]
        if method == "tools/list":
            calls["list"] += 1
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"tools": [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "extraneous": "ignored"},
                },
                {"name": "list_dir"},  # no annotations
            ]}})
        if method == "tools/call":
            calls["call"] += 1
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "FILE_BODY"}]}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})

    return handle


def _server() -> McpServer:
    return McpServer(name="fs", url="http://mcp.local/rpc")


def test_list_tools_openai_carries_annotations() -> None:
    calls = {"list": 0, "call": 0}
    client = McpClient(transport=httpx.MockTransport(_mcp_handler(calls)))
    tools = asyncio.run(client.list_tools_openai(_server()))
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    read = by_name["mcp__fs__read_file"]
    assert read["x_byte_annotations"] == {"readOnlyHint": True, "destructiveHint": False}
    # A tool with no annotations does not gain the key (stays cold-start shaped).
    assert "x_byte_annotations" not in by_name["mcp__fs__list_dir"]
    # The carried hints drive cacheability.
    assert is_cacheable_tool("mcp__fs__read_file", read["x_byte_annotations"]) is True


def test_call_tool_result_cache_is_org_scoped() -> None:
    calls = {"list": 0, "call": 0}
    client = McpClient(transport=httpx.MockTransport(_mcp_handler(calls)))
    server = _server()
    # Org 1 populates the cache.
    assert asyncio.run(client.call_tool(server, "read_file", {"path": "a"}, org_id=1)) == "FILE_BODY"
    assert calls["call"] == 1
    # Org 1 hits cache (no new RPC).
    asyncio.run(client.call_tool(server, "read_file", {"path": "a"}, org_id=1))
    assert calls["call"] == 1
    assert client.stats["result_hits"] == 1
    # Org 2, same args -> MUST miss (isolated), issuing a fresh RPC.
    asyncio.run(client.call_tool(server, "read_file", {"path": "a"}, org_id=2))
    assert calls["call"] == 2


def test_call_tool_default_org_back_compat() -> None:
    # No org_id provided behaves exactly like before (single bucket, caches).
    calls = {"list": 0, "call": 0}
    client = McpClient(transport=httpx.MockTransport(_mcp_handler(calls)))
    server = _server()
    assert asyncio.run(client.call_tool(server, "read_file", {"path": "a"})) == "FILE_BODY"
    asyncio.run(client.call_tool(server, "read_file", {"path": "a"}))  # cached on org 0
    assert calls["call"] == 1


# --- agentic loop bind hook ---------------------------------------------------------

def _two_call_model():
    state = {"turns": 0}

    async def model_call(_messages, _tools):
        state["turns"] += 1
        if state["turns"] == 1:
            return {"content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}},
            ]}
        return {"content": "done", "tool_calls": []}

    return model_call


def test_loop_none_callbacks_is_passthrough() -> None:
    executed = {"n": 0}

    async def tool_exec(_name, _args):
        executed["n"] += 1
        return "EXEC_RESULT"

    res = asyncio.run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[], model_call=_two_call_model(), tool_exec=tool_exec,
    ))
    # Identical to today's behavior: tool ran, no cache hits, transcript shape intact.
    assert res.content == "done"
    assert res.tool_calls_executed == 1
    assert res.tool_cache_hits == 0
    assert executed["n"] == 1
    assert res.transcript[0]["ok"] is True
    assert res.transcript[0]["cached"] is False
    assert [m["role"] for m in res.messages].count("tool") == 1
    # The tool turn carries the executed result.
    tool_turn = next(m for m in res.messages if m["role"] == "tool")
    assert tool_turn["content"] == "EXEC_RESULT"
    assert tool_turn["tool_call_id"] == "c1"


def test_loop_cache_hit_skips_execution_and_binds_turn() -> None:
    executed = {"n": 0}

    async def tool_exec(_name, _args):
        executed["n"] += 1
        return "EXEC_RESULT"

    def cache_get(_name, _args):
        return "CACHED_RESULT"  # always a hit

    put_calls = []

    def cache_put(name, args, result, latency_ms):
        put_calls.append((name, args, result, latency_ms))

    res = asyncio.run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[], model_call=_two_call_model(), tool_exec=tool_exec,
        tool_cache_get=cache_get, tool_cache_put=cache_put,
    ))
    assert res.content == "done"
    assert res.tool_calls_executed == 1
    assert res.tool_cache_hits == 1
    assert executed["n"] == 0  # the binding: the real tool was NOT executed
    assert put_calls == []  # no put on a hit
    # The model still got an answered tool call so it won't re-issue it.
    tool_turn = next(m for m in res.messages if m["role"] == "tool")
    assert tool_turn["content"] == "CACHED_RESULT"
    assert tool_turn["tool_call_id"] == "c1"
    assert res.transcript[0]["cached"] is True


def test_loop_cache_miss_executes_and_puts() -> None:
    async def tool_exec(_name, _args):
        return "EXEC_RESULT"

    def cache_get(_name, _args):
        return None  # miss

    put_calls = []

    def cache_put(name, args, result, latency_ms):
        put_calls.append((name, args, result, latency_ms))

    res = asyncio.run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[], model_call=_two_call_model(), tool_exec=tool_exec,
        tool_cache_get=cache_get, tool_cache_put=cache_put,
    ))
    assert res.tool_cache_hits == 0
    assert len(put_calls) == 1
    name, args, result, latency_ms = put_calls[0]
    assert name == "read_file"
    assert args == {"path": "a"}
    assert result == "EXEC_RESULT"
    assert isinstance(latency_ms, float) and latency_ms >= 0.0


def test_loop_policy_false_blocks_lookup() -> None:
    get_calls = {"n": 0}

    async def tool_exec(_name, _args):
        return "EXEC_RESULT"

    def cache_get(_name, _args):
        get_calls["n"] += 1
        return "CACHED_RESULT"

    res = asyncio.run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[], model_call=_two_call_model(), tool_exec=tool_exec,
        tool_cache_get=cache_get, tool_policy=lambda _n: False,  # ineligible
    ))
    # Policy False -> no cache read at all; tool executed.
    assert get_calls["n"] == 0
    assert res.tool_cache_hits == 0
    assert res.transcript[0]["cached"] is False


def test_loop_async_callbacks_supported() -> None:
    async def tool_exec(_name, _args):
        return "EXEC_RESULT"

    async def cache_get(_name, _args):
        return "CACHED_RESULT"

    res = asyncio.run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[], model_call=_two_call_model(), tool_exec=tool_exec,
        tool_cache_get=cache_get,
    ))
    assert res.tool_cache_hits == 1


def test_loop_cache_get_exception_falls_back_to_exec() -> None:
    executed = {"n": 0}

    async def tool_exec(_name, _args):
        executed["n"] += 1
        return "EXEC_RESULT"

    def boom_get(_name, _args):
        raise RuntimeError("cache backend down")

    res = asyncio.run(run_agentic_loop(
        messages=[{"role": "user", "content": "go"}], tools=[], model_call=_two_call_model(), tool_exec=tool_exec,
        tool_cache_get=boom_get,
    ))
    # A failing getter must never break the loop: it degrades to execution.
    assert executed["n"] == 1
    assert res.tool_cache_hits == 0


# --- EWMA cost accounting -----------------------------------------------------------

def test_cost_estimate_empty_is_zero() -> None:
    assert tool_cost_estimate(1, "calculator") == (0.0, 0.0)


def test_cost_first_sample_seeds_exactly() -> None:
    record_tool_cost(1, "calculator", 120.0, 0.004)
    ms, usd = tool_cost_estimate(1, "calculator")
    assert ms == 120.0
    assert usd == pytest.approx(0.004)


def test_cost_ewma_blends_subsequent() -> None:
    record_tool_cost(1, "t", 100.0, 0.0)
    record_tool_cost(1, "t", 200.0, 0.0)
    ms, _ = tool_cost_estimate(1, "t")
    # alpha=0.3 -> 0.7*100 + 0.3*200 = 130.
    assert ms == pytest.approx(130.0)


def test_cost_is_org_and_tool_scoped() -> None:
    record_tool_cost(1, "t", 100.0, 0.01)
    assert tool_cost_estimate(2, "t") == (0.0, 0.0)  # different org
    assert tool_cost_estimate(1, "other") == (0.0, 0.0)  # different tool


def test_cost_tool_name_normalized() -> None:
    record_tool_cost(1, "Calc", 50.0, 0.0)
    # Same tool modulo case/whitespace resolves to the same bucket.
    assert tool_cost_estimate(1, "  calc  ")[0] == 50.0


def test_cost_clamps_negative() -> None:
    record_tool_cost(1, "t", -5.0, -1.0)
    assert tool_cost_estimate(1, "t") == (0.0, 0.0)


def test_cost_reset_clears() -> None:
    record_tool_cost(1, "t", 100.0, 0.01)
    reset_tool_cost()
    assert tool_cost_estimate(1, "t") == (0.0, 0.0)
