"""byte_toolspace engine purity tests: paging, stubs, catalog deferral, search, virtual calls."""

from __future__ import annotations

import json

from byte_toolspace import (
    VIRTUAL_RECALL_TOOL,
    VIRTUAL_SEARCH_TOOL,
    ToolspacePolicy,
    apply_paging,
    defer_catalog,
    make_handle,
    page_candidates,
    page_stub,
    parse_virtual_calls,
    recall_tool_schema,
    render_recall_result,
    render_search_result,
    search_deferred,
    tool_search_schema,
)
from byte_toolspace.engine import call_arguments

BIG_RESULT = "\n".join(f"line {index}: def handler_{index}(): return {index}" for index in range(220))


def _episode_messages() -> list[dict]:
    return [
        {"role": "system", "content": "You are the Byte coding agent."},
        {"role": "user", "content": "Refactor the handler module."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": BIG_RESULT},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "run_tests", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "exit code 1\nFAILED tests/test_handler.py - assertion error"},
        {"role": "assistant", "content": "I will fix the failing test."},
        {"role": "user", "content": "Go ahead."},
    ]


def test_page_candidates_selects_old_big_clean_results() -> None:
    candidates = page_candidates(_episode_messages(), min_tokens=200, keep_recent=2)
    assert len(candidates) == 1
    assert candidates[0]["index"] == 3
    assert candidates[0]["tokens"] >= 200


def test_page_candidates_never_pages_errors_or_recent() -> None:
    messages = _episode_messages()
    candidates = page_candidates(messages, min_tokens=1, keep_recent=2)
    indices = {c["index"] for c in candidates}
    assert 5 not in indices, "error-like results must never page"
    candidates_recent = page_candidates(messages, min_tokens=1, keep_recent=10)
    assert candidates_recent == [], "results inside the keep-recent window must never page"


def test_apply_paging_round_trip_is_lossless_via_handle() -> None:
    messages = _episode_messages()
    candidates = page_candidates(messages, min_tokens=200, keep_recent=2)
    paged = apply_paging(messages, candidates)
    stub = paged[3]["content"]
    assert stub.startswith("[byte-archived:")
    assert VIRTUAL_RECALL_TOOL in stub
    assert make_handle(BIG_RESULT) in stub
    assert paged[5]["content"] == messages[5]["content"], "non-paged messages untouched"
    assert render_recall_result(BIG_RESULT, make_handle(BIG_RESULT)) == BIG_RESULT


def test_page_stub_carries_digest_and_size() -> None:
    stub = page_stub("abc123", BIG_RESULT)
    assert "size=" in stub and "lines=220" in stub and "line 0:" in stub


def test_defer_catalog_within_budget_passthrough() -> None:
    tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": "small"}} for i in range(3)]
    inline, deferred, metrics = defer_catalog(tools, budget_tokens=10_000, keep_top=10)
    assert inline == tools and deferred == [] and metrics["status"] == "within_budget"


def test_defer_catalog_keeps_pinned_and_top_usage() -> None:
    tools = [
        {"type": "function", "function": {"name": f"tool_{i}", "description": "x" * 400, "parameters": {"type": "object", "properties": {}}}}
        for i in range(30)
    ]
    inline, deferred, metrics = defer_catalog(
        tools,
        budget_tokens=800,
        keep_top=4,
        usage_ranks={"tool_29": 9.0, "tool_7": 5.0},
        pinned={"tool_3"},
    )
    names = [t["function"]["name"] for t in inline if t["function"]["name"] != VIRTUAL_SEARCH_TOOL]
    assert "tool_3" in names, "pinned stays inline"
    assert "tool_29" in names and "tool_7" in names, "usage leaders stay inline"
    assert inline[-1]["function"]["name"] == VIRTUAL_SEARCH_TOOL
    assert metrics["status"] == "deferred"
    assert metrics["schema_tokens_saved"] > 0
    assert len(inline) - 1 + len(deferred) == len(tools), "deferral never loses a tool"


def test_search_deferred_matches_name_and_description() -> None:
    deferred = [
        {"type": "function", "function": {"name": "send_invoice", "description": "Send a billing invoice to a customer"}},
        {"type": "function", "function": {"name": "list_repos", "description": "List source repositories"}},
    ]
    matches = search_deferred("billing invoice", deferred)
    assert matches and matches[0]["function"]["name"] == "send_invoice"
    assert search_deferred("", deferred) == []
    payload = json.loads(render_search_result(matches))
    assert payload["matched_tools"][0]["function"]["name"] == "send_invoice"


def test_parse_virtual_calls_splits_shapes() -> None:
    calls = [
        {"id": "1", "function": {"name": VIRTUAL_RECALL_TOOL, "arguments": '{"handle": "abc"}'}},
        {"id": "2", "function": {"name": "read_file", "arguments": "{}"}},
        {"id": "3", "name": VIRTUAL_SEARCH_TOOL, "arguments": '{"query": "x"}'},
    ]
    virtual, real = parse_virtual_calls(calls)
    assert len(virtual) == 2 and len(real) == 1
    assert call_arguments(virtual[0]) == {"handle": "abc"}
    assert call_arguments({"function": {"name": "x", "arguments": "not json"}}) == {}


def test_schemas_are_openai_shaped() -> None:
    for schema in (recall_tool_schema(), tool_search_schema()):
        assert schema["type"] == "function"
        assert schema["function"]["name"] in {VIRTUAL_RECALL_TOOL, VIRTUAL_SEARCH_TOOL}
        assert schema["function"]["parameters"]["type"] == "object"


def test_policy_gating() -> None:
    assert ToolspacePolicy(mode="active").active
    assert not ToolspacePolicy(mode="off").engaged
    assert ToolspacePolicy(mode="shadow").engaged
    assert not ToolspacePolicy(mode="active", org_enabled=False).active
