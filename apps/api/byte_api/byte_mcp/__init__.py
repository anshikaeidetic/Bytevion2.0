"""Workspace-scoped MCP connections, tool discovery, and deterministic calls."""

from .client import (
    McpClient,
    McpError,
    McpServer,
    mcp_tool_name,
    split_mcp_tool_name,
)
from .manager import McpManager

__all__ = [
    "McpClient",
    "McpError",
    "McpManager",
    "McpServer",
    "mcp_tool_name",
    "split_mcp_tool_name",
]
