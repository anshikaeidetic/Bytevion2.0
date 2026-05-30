"""Byte MCP host: connect to upstream MCP servers, cache their tool lists and
deterministic tool results, and expose their tools to the gateway in OpenAI shape.

All behaviour is opt-in (BYTE_MCP_AWARE_ENABLED) and per-org; nothing here runs on a
normal chat request unless the org has registered MCP servers and the flag is on.
"""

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
