from __future__ import annotations

from typing import Any

from .client import McpClient, McpError, McpServer, split_mcp_tool_name


class McpManager:
    """Glue over a set of an org's MCP servers: aggregate their tools (namespaced) into one
    OpenAI-shaped list, and route a returned tool call back to the server that owns it. A
    server that is unreachable when listing is skipped rather than failing the whole turn."""

    def __init__(self, client: McpClient, servers: list[McpServer], *, org_id: Any = 0) -> None:
        self._client = client
        self._servers: dict[str, McpServer] = {s.name: s for s in servers}
        # The owning org. Threaded into call_tool so the client's per-tool result cache is org-scoped
        # (P0 tenant isolation). Defaults to 0 for back-compat (single-tenant callers).
        self._org_id = org_id

    def has_servers(self) -> bool:
        return bool(self._servers)

    @staticmethod
    def is_mcp_tool(name: str) -> bool:
        return split_mcp_tool_name(name) is not None

    async def aggregate_tools_detailed(self, *, use_cache: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Aggregate every server's tools AND surface per-server failures instead of
        swallowing them: a down server still doesn't block the others' tools, but the
        caller gets one {"server", "code", "detail"} entry per failure so a half-degraded
        fleet is visible (stamped onto the request's optimizations payload upstream)."""
        merged: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for server in self._servers.values():
            try:
                merged.extend(await self._client.list_tools_openai(server, use_cache=use_cache))
            except McpError as exc:
                errors.append({"server": server.name, "code": exc.code, "detail": str(exc.detail)[:300]})
        return merged, errors

    async def aggregate_tools(self, *, use_cache: bool = True) -> list[dict[str, Any]]:
        # Back-compat shape: tools only, per-server errors dropped.
        tools, _errors = await self.aggregate_tools_detailed(use_cache=use_cache)
        return tools

    async def call(self, name: str, arguments: Any, *, use_cache: bool = True, org_id: Any = None) -> str:
        parts = split_mcp_tool_name(name)
        if not parts:
            raise McpError("BYTE_MCP_TOOL_UNKNOWN", name)
        server_name, tool = parts
        server = self._servers.get(server_name)
        if server is None:
            raise McpError("BYTE_MCP_SERVER_UNKNOWN", server_name)
        scoped_org = self._org_id if org_id is None else org_id
        return await self._client.call_tool(server, tool, arguments, use_cache=use_cache, org_id=scoped_org)
