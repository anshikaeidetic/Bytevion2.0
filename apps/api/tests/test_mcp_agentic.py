from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import httpx
from byte_api import product as byte_product
from byte_api.app import create_app
from byte_api.byte_agentic import run_agentic_loop
from byte_api.byte_mcp import McpClient, McpError, McpManager, McpServer, mcp_tool_name, split_mcp_tool_name
from byte_api.byte_mcp.client import _result_to_text
from fastapi.testclient import TestClient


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


# --- C0c: full-protocol client (initialize/session, pagination, multi-frame SSE,
# --- schema sanitizing, loud per-server errors, structured test endpoint) ------------


def _init_response(body: dict[str, Any], *, protocol: str = "2025-06-18", session_id: str = "") -> httpx.Response:
    headers = {"Mcp-Session-Id": session_id} if session_id else {}
    return httpx.Response(
        200,
        headers=headers,
        json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": protocol, "capabilities": {}, "serverInfo": {"name": "fixture", "version": "1"}}},
    )


def test_mcp_client_initialize_handshake_then_session_headers() -> None:
    seen: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"method": body.get("method"), "params": body.get("params") or {}, "headers": dict(request.headers)})
        if body.get("method") == "initialize":
            return _init_response(body, protocol="2025-03-26", session_id="sess-42")
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        assert body.get("method") == "tools/list"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "read_file", "inputSchema": {"type": "object", "properties": {}}}]}})

    client = McpClient(transport=httpx.MockTransport(handle))
    tools = asyncio.run(client.list_tools_openai(_server()))
    assert [t["function"]["name"] for t in tools] == ["mcp__fs__read_file"]

    methods = [s["method"] for s in seen]
    # initialize runs FIRST, gets confirmed, and only then does discovery happen.
    assert methods[0] == "initialize"
    assert methods.index("notifications/initialized") < methods.index("tools/list")
    init = seen[0]
    assert init["params"]["protocolVersion"] == "2025-06-18"
    assert init["params"]["clientInfo"]["name"] == "byte-gateway"
    # The follow-up rpc echoes the server's session id + the NEGOTIATED (older) version.
    listing = seen[methods.index("tools/list")]
    assert listing["headers"]["mcp-session-id"] == "sess-42"
    assert listing["headers"]["mcp-protocol-version"] == "2025-03-26"


def test_mcp_tools_list_follows_next_cursor_until_absent() -> None:
    list_ids: list[Any] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body.get("method")
        if method == "initialize":
            return _init_response(body)
        if method == "notifications/initialized":
            return httpx.Response(202)
        assert method == "tools/list"
        list_ids.append(body.get("id"))
        cursor = (body.get("params") or {}).get("cursor")
        if not cursor:
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "alpha", "inputSchema": {"type": "object"}}], "nextCursor": "page-2"}})
        assert cursor == "page-2"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "beta", "inputSchema": {"type": "object"}}]}})

    client = McpClient(transport=httpx.MockTransport(handle))
    tools = asyncio.run(client.list_tools_openai(_server()))
    # The union of BOTH pages, in order — the old single-shot call dropped page two.
    assert [t["function"]["name"] for t in tools] == ["mcp__fs__alpha", "mcp__fs__beta"]
    # Monotonic request ids: the two page fetches must not reuse one fixed id.
    assert len(list_ids) == 2 and list_ids[0] != list_ids[1]


def test_mcp_sse_notification_frame_before_response_is_skipped() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body.get("method")
        if method == "initialize":
            return _init_response(body)
        if method == "notifications/initialized":
            return httpx.Response(202)
        assert method == "tools/call"
        response_frame = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": "REAL_RESULT"}]}})
        frames = (
            'data: {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1, "total": 2}}\n\n'
            f"data: {response_frame}\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=frames.encode())

    client = McpClient(transport=httpx.MockTransport(handle))
    out = asyncio.run(client.call_tool(_server(), "read_file", {"path": "a"}))
    # The id-matched frame is the answer; the old first-frame-only parser returned the
    # progress notification, whose missing result rendered as "null".
    assert out == "REAL_RESULT"


def test_aggregate_tools_detailed_surfaces_per_server_failures() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "dead.local":
            return httpx.Response(500, text="upstream exploded")
        body = json.loads(request.content)
        method = body.get("method")
        if method == "initialize":
            return _init_response(body)
        if method == "notifications/initialized":
            return httpx.Response(202)
        assert method == "tools/list"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "read_file", "inputSchema": {"type": "object"}}]}})

    client = McpClient(transport=httpx.MockTransport(handle))
    live = McpServer(name="fs", url="http://mcp.local/rpc")
    dead = McpServer(name="ghost", url="http://dead.local/rpc")
    manager = McpManager(client, [live, dead])

    tools, errors = asyncio.run(manager.aggregate_tools_detailed())
    # The live server's tools still flow, and the dead one is REPORTED, not swallowed.
    assert [t["function"]["name"] for t in tools] == ["mcp__fs__read_file"]
    assert errors == [{"server": "ghost", "code": "BYTE_MCP_REQUEST_FAILED", "detail": "upstream exploded"}]
    # Back-compat: aggregate_tools keeps answering tools-only.
    tools_only = asyncio.run(manager.aggregate_tools())
    assert [t["function"]["name"] for t in tools_only] == ["mcp__fs__read_file"]


def test_list_tools_openai_sanitizes_malformed_input_schema() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        method = body.get("method")
        if method == "initialize":
            return _init_response(body)
        if method == "notifications/initialized":
            return httpx.Response(202)
        assert method == "tools/list"
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [
            {"name": "bad_shape", "inputSchema": ["not", "a", "schema"]},
            {"name": "bad_type", "inputSchema": {"type": "string"}},
            {"name": "good", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
        ]}})

    client = McpClient(transport=httpx.MockTransport(handle))
    tools = asyncio.run(client.list_tools_openai(_server()))
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    # Non-dict or non-object schemas (providers reject those) are replaced with the
    # empty-object schema, and the substitution is marked so nothing happens silently.
    for name in ("mcp__fs__bad_shape", "mcp__fs__bad_type"):
        assert by_name[name]["parameters"] == {"type": "object", "properties": {}}
        assert by_name[name]["x_byte_schema_sanitized"] is True
    good = by_name["mcp__fs__good"]
    assert good["parameters"]["properties"] == {"q": {"type": "string"}}
    assert "x_byte_schema_sanitized" not in good


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"mcp-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"MCP C0c {suffix}"},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_mcp_test_endpoint_unreachable_returns_structured_502(monkeypatch: Any) -> None:
    def down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed")

    monkeypatch.setattr(byte_product, "McpClient", lambda: McpClient(transport=httpx.MockTransport(down)))
    with TestClient(create_app()) as client:
        headers = _signup(client)
        created = client.post("/api/v1/mcp/servers", headers=headers, json={"name": f"dead-{uuid4().hex[:8]}", "url": "http://dead.mcp.test/rpc"})
        assert created.status_code == 200, created.text
        server_id = created.json()["id"]

        res = client.post(f"/api/v1/mcp/servers/{server_id}/test", headers=headers)
        # Unreachable is an upstream failure: 502 with the machine code AND the transport
        # reason — not the old flat 400 carrying a bare code string.
        assert res.status_code == 502, res.text
        detail = res.json()["detail"]
        assert detail["code"] == "BYTE_MCP_UNREACHABLE"
        assert "connection attempts failed" in detail["detail"]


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
