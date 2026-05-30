from __future__ import annotations

from typing import Any

from .client import McpClient, McpError, McpServer, split_mcp_tool_name


class McpManager:
    """Glue over a set of an org's MCP servers: aggregate their tools (namespaced) into one
    OpenAI-shaped list, and route a returned tool call back to the server that owns it. A
    server that is unreachable when listing is skipped rather than failing the whole turn."""

    def __init__(self, client: McpClient, servers: list[McpServer]) -> None:
        self._client = client
        self._servers: dict[str, McpServer] = {s.name: s for s in servers}

    def has_servers(self) -> bool:
        return bool(self._servers)

    @staticmethod
    def is_mcp_tool(name: str) -> bool:
        return split_mcp_tool_name(name) is not None

    async def aggregate_tools(self, *, use_cache: bool = True) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for server in self._servers.values():
            try:
                merged.extend(await self._client.list_tools_openai(server, use_cache=use_cache))
            except McpError:
                continue  # a down server shouldn't block the others' tools
        return merged

    async def call(self, name: str, arguments: Any, *, use_cache: bool = True) -> str:
        parts = split_mcp_tool_name(name)
        if not parts:
            raise McpError("BYTE_MCP_TOOL_UNKNOWN", name)
        server_name, tool = parts
        server = self._servers.get(server_name)
        if server is None:
            raise McpError("BYTE_MCP_SERVER_UNKNOWN", server_name)
        return await self._client.call_tool(server, tool, arguments, use_cache=use_cache)
