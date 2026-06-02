from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# Tool names exposed to the model are namespaced so two servers can offer a tool with the
# same bare name without colliding (and so the agentic layer can route a call back to the
# right server). Mirrors the convention coding agents already use for MCP tools.
_PREFIX = "mcp__"
_SEP = "__"


def mcp_tool_name(server: str, tool: str) -> str:
    return f"{_PREFIX}{server}{_SEP}{tool}"


def split_mcp_tool_name(name: str) -> tuple[str, str] | None:
    if not isinstance(name, str) or not name.startswith(_PREFIX):
        return None
    rest = name[len(_PREFIX):]
    idx = rest.find(_SEP)
    if idx <= 0:
        return None
    return rest[:idx], rest[idx + len(_SEP):]


class McpError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


@dataclass(slots=True)
class McpServer:
    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class _Cached:
    value: Any
    expires_at: float


def _args_hash(name: str, arguments: Any) -> str:
    blob = json.dumps({"n": name, "a": arguments}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# MCP tool annotation hints we propagate for the cache layer. Only these keys are
# carried through; anything else a server attaches is ignored so the emitted tool
# stays a stable, minimal shape.
_ANNOTATION_HINTS = ("readOnlyHint", "idempotentHint", "destructiveHint", "openWorldHint")


def _normalize_annotations(raw: Any) -> dict[str, bool]:
    """Extract the recognized boolean cacheability hints from a tool's MCP
    `annotations`. Returns a dict containing only the hints that were present
    and boolean-coercible; an empty dict when none apply (so callers can treat
    'no annotations' as the cold-start path)."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, bool] = {}
    for hint in _ANNOTATION_HINTS:
        if hint in raw:
            out[hint] = bool(raw[hint])
    return out


def _parse_rpc(resp: httpx.Response) -> dict[str, Any]:
    ctype = resp.headers.get("content-type", "")
    text = resp.text
    if "text/event-stream" in ctype:
        # Streamable-HTTP servers may answer a single request with one SSE data frame.
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    try:
                        return json.loads(payload)
                    except json.JSONDecodeError:
                        continue
        raise McpError("BYTE_MCP_RESPONSE_INVALID")
    try:
        data = resp.json()
    except Exception as exc:
        raise McpError("BYTE_MCP_RESPONSE_INVALID") from exc
    return data if isinstance(data, dict) else {"result": data}


class McpClient:
    """Minimal MCP client over streamable HTTP (JSON-RPC 2.0). Caches tools/list and
    deterministic tools/call results in-process with a TTL. Safe to share across requests.
    """

    def __init__(self, *, tools_ttl: float = 300.0, result_ttl: float = 300.0, timeout: float = 30.0, transport: Any = None) -> None:
        self._tools: dict[str, _Cached] = {}
        self._results: dict[str, _Cached] = {}
        self._tools_ttl = max(1.0, tools_ttl)
        self._result_ttl = max(1.0, result_ttl)
        self._timeout = timeout
        self._transport = transport  # for tests; httpx.AsyncClient(transport=None) is the live default
        self.stats: dict[str, int] = {"tools_list_hits": 0, "tools_list_miss": 0, "result_hits": 0, "result_miss": 0}

    async def _rpc(self, server: McpServer, method: str, params: dict[str, Any]) -> Any:
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        headers = {"content-type": "application/json", "accept": "application/json, text/event-stream", **(server.headers or {})}
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                resp = await client.post(server.url, headers=headers, json=body)
        except httpx.RequestError as exc:
            raise McpError("BYTE_MCP_UNREACHABLE", str(exc)[:200]) from exc
        if resp.status_code >= 400:
            raise McpError("BYTE_MCP_REQUEST_FAILED", resp.text[:300])
        data = _parse_rpc(resp)
        if data.get("error"):
            raise McpError("BYTE_MCP_RPC_ERROR", json.dumps(data["error"], default=str)[:300])
        return data.get("result")

    # --- tool discovery --------------------------------------------------------------
    async def list_tools_raw(self, server: McpServer, *, use_cache: bool = True) -> list[dict[str, Any]]:
        now = time.time()
        cached = self._tools.get(server.url)
        if use_cache and cached and cached.expires_at > now:
            self.stats["tools_list_hits"] += 1
            return cached.value
        self.stats["tools_list_miss"] += 1
        result = await self._rpc(server, "tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else []
        tools = [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []
        self._tools[server.url] = _Cached(tools, now + self._tools_ttl)
        return tools

    async def list_tools_openai(self, server: McpServer, *, use_cache: bool = True) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tool in await self.list_tools_raw(server, use_cache=use_cache):
            name = str(tool.get("name") or "")
            if not name:
                continue
            schema = tool.get("inputSchema") if isinstance(tool.get("inputSchema"), dict) else {"type": "object", "properties": {}}
            function: dict[str, Any] = {
                "name": mcp_tool_name(server.name, name),
                "description": str(tool.get("description") or ""),
                "parameters": schema,
            }
            # Carry MCP cacheability hints (readOnlyHint / idempotentHint /
            # destructiveHint / openWorldHint) through to the emitted tool so the
            # cache layer can decide cacheability per tool instead of guessing.
            annotations = _normalize_annotations(tool.get("annotations"))
            if annotations:
                function["x_byte_annotations"] = annotations
            out.append({"type": "function", "function": function})
        return out

    # --- tool execution --------------------------------------------------------------
    async def call_tool(self, server: McpServer, tool: str, arguments: Any, *, use_cache: bool = True, org_id: Any = 0) -> str:
        # Org-scope the per-process result cache so one tenant can never read
        # another tenant's cached tool output. org_id defaults to 0 for back-compat.
        key = f"{org_id}::{server.url}::{_args_hash(tool, arguments)}"
        now = time.time()
        cached = self._results.get(key)
        if use_cache and cached and cached.expires_at > now:
            self.stats["result_hits"] += 1
            return cached.value
        self.stats["result_miss"] += 1
        result = await self._rpc(server, "tools/call", {"name": tool, "arguments": arguments or {}})
        text = _result_to_text(result)
        if use_cache and not (isinstance(result, dict) and result.get("isError")):
            self._results[key] = _Cached(text, now + self._result_ttl)
        return text


def _result_to_text(result: Any) -> str:
    if not isinstance(result, dict):
        return json.dumps(result, default=str)
    content = result.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif block.get("type"):
                    parts.append(json.dumps(block, default=str))
        if parts:
            return "\n".join(parts)
    if isinstance(result.get("structuredContent"), dict | list):
        return json.dumps(result["structuredContent"], default=str)
    return json.dumps(result, default=str)
