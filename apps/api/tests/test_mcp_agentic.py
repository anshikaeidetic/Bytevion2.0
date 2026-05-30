from __future__ import annotations

import asyncio
import json

import httpx

from byte_api.byte_agentic import run_agentic_loop
from byte_api.byte_mcp import McpClient, McpError, McpManager, McpServer, mcp_tool_name, split_mcp_tool_name
from byte_api.byte_mcp.client import _result_to_text


def _server() -> McpServer:
    return McpServer(name="fs", url="http://mcp.local/rpc", headers={"x-test": "1"})


def _handler(calls: dict[str, int]):
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body["method"]
        if method == "tools/list":
            calls["list"] += 1
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"tools": [
                {"name": "read_file", "description": "Read a file", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"name": "list_dir"},
            ]}})
        if method == "tools/call":
            calls["call"] += 1
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "FILE_BODY"}]}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})

    return handle


def test_mcp_tool_name_roundtrip() -> None:
    assert mcp_tool_name("fs", "read_file") == "mcp__fs__read_file"
    assert split_mcp_tool_name("mcp__fs__read_file") == ("fs", "read_file")
    assert split_mcp_tool_name("read_file") is None
    assert split_mcp_tool_name("mcp__only") is None


def test_result_to_text_variants() -> None:
    assert _result_to_text({"content": [{"type": "text", "text": "hi"}]}) == "hi"
    assert json.loads(_result_to_text({"structuredContent": {"a": 1}})) == {"a": 1}
    assert _result_to_text("plain") == '"plain"'


def test_mcp_client_list_and_cache() -> None:
    calls = {"list": 0, "call": 0}
    client = McpClient(transport=httpx.MockTransport(_handler(calls)))
    server = _server()

    tools = asyncio.run(client.list_tools_openai(server))
    names = [t["function"]["name"] for t in tools]
    assert "mcp__fs__read_file" in names and "mcp__fs__list_dir" in names
    assert tools[0]["function"]["parameters"]["type"] == "object"
    asyncio.run(client.list_tools_openai(server))  # cache hit
    assert calls["list"] == 1
    assert client.stats["tools_list_hits"] == 1


def test_mcp_client_call_and_result_cache() -> None:
    calls = {"list": 0, "call": 0}
    client = McpClient(transport=httpx.MockTransport(_handler(calls)))
    server = _server()
    assert asyncio.run(client.call_tool(server, "read_file", {"path": "a"})) == "FILE_BODY"
    asyncio.run(client.call_tool(server, "read_file", {"path": "a"}))  # cached
    assert calls["call"] == 1
    asyncio.run(client.call_tool(server, "read_file", {"path": "b"}))  # different args -> miss
    assert calls["call"] == 2


def test_mcp_client_errors() -> None:
    def boom(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream down")

    client = McpClient(transport=httpx.MockTransport(boom))
    try:
        asyncio.run(client.list_tools_raw(_server()))
        raise AssertionError("expected McpError")
    except McpError as exc:
        assert exc.code == "BYTE_MCP_REQUEST_FAILED"


def test_mcp_manager_aggregate_and_route() -> None:
    calls = {"list": 0, "call": 0}
    client = McpClient(transport=httpx.MockTransport(_handler(calls)))
    manager = McpManager(client, [_server()])
    assert manager.has_servers()
    assert McpManager.is_mcp_tool("mcp__fs__read_file") is True
    assert McpManager.is_mcp_tool("read_file") is False
    tools = asyncio.run(manager.aggregate_tools())
    assert any(t["function"]["name"] == "mcp__fs__read_file" for t in tools)
    assert asyncio.run(manager.call("mcp__fs__read_file", {"path": "a"})) == "FILE_BODY"
    for bad in ("read_file", "mcp__other__x"):
        try:
            asyncio.run(manager.call(bad, {}))
            raise AssertionError("expected McpError")
        except McpError:
            pass


def test_agentic_loop_executes_tools_then_answers() -> None:
    state = {"turns": 0, "tools": []}

    async def model_call(_messages, _tools):
        state["turns"] += 1
        if state["turns"] == 1:
            return {"content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "mcp__fs__read_file", "arguments": "{\"path\": \"a\"}"}},
                {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ]}
        return {"content": "all done", "tool_calls": []}

    async def tool_exec(name, _args):
        state["tools"].append(name)
        return f"{name}:ok"

    result = asyncio.run(run_agentic_loop(messages=[{"role": "user", "content": "go"}], tools=[], model_call=model_call, tool_exec=tool_exec))
    assert result.content == "all done"
    assert result.iterations == 2
    assert result.tool_calls_executed == 2
    assert sorted(state["tools"]) == ["get_weather", "mcp__fs__read_file"]
    assert [m["role"] for m in result.messages].count("tool") == 2


def test_agentic_loop_no_tools_and_tool_error() -> None:
    async def model_call_plain(_messages, _tools):
        return {"content": "direct answer", "tool_calls": []}

    async def never(_name, _args):
        raise AssertionError("should not run")

    res = asyncio.run(run_agentic_loop(messages=[{"role": "user", "content": "hi"}], tools=[], model_call=model_call_plain, tool_exec=never))
    assert res.content == "direct answer" and res.iterations == 1 and res.tool_calls_executed == 0

    turns = {"n": 0}

    async def model_call_once(_messages, _tools):
        turns["n"] += 1
        if turns["n"] == 1:
            return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "boom", "arguments": "{}"}}]}
        return {"content": "recovered", "tool_calls": []}

    async def failing(_name, _args):
        raise RuntimeError("tool blew up")

    res2 = asyncio.run(run_agentic_loop(messages=[{"role": "user", "content": "x"}], tools=[], model_call=model_call_once, tool_exec=failing))
    assert res2.content == "recovered"
    assert res2.transcript and res2.transcript[0]["ok"] is False
