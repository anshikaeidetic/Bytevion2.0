"""Byte Gateway-Virtual Toolspace.

Public surface for the toolspace engine. See :mod:`byte_toolspace.engine` for the design document.
"""

from .engine import (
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
    virtual_tool_names,
)

__all__ = [
    "VIRTUAL_RECALL_TOOL",
    "VIRTUAL_SEARCH_TOOL",
    "ToolspacePolicy",
    "apply_paging",
    "defer_catalog",
    "make_handle",
    "page_candidates",
    "page_stub",
    "parse_virtual_calls",
    "recall_tool_schema",
    "render_recall_result",
    "render_search_result",
    "search_deferred",
    "tool_search_schema",
    "virtual_tool_names",
]
