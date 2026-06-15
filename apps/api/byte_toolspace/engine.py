"""Byte Gateway-Virtual Toolspace engine.

Agentic harnesses resend the whole transcript and the whole tool catalog on every turn, so an
episode's token cost grows roughly quadratically with its length and a large MCP catalog taxes
every single hop. The gateway sits between the model and the harness and can interpose a VIRTUAL
toolspace that neither side has to know about:

  * **Context paging with lossless recall.** A tool result the model has already consumed (older
    than the last R assistant turns, big, not an error, not referenced by the latest turn) is
    paged out of the transcript and replaced with a deterministic stub carrying a handle and a
    head/tail digest. The gateway injects a virtual ``byte_recall`` tool; if the model ever needs
    the full content again it calls the tool, and the GATEWAY serves it locally — appending the
    synthetic tool turn and re-calling the provider — without a harness round trip. Context stops
    growing without information loss, and context-window-overflow failures disappear.
  * **Deferred tool catalogs.** When the catalog exceeds a schema-token budget, only the top-K
    tools by measured per-workspace usage stay inline plus a virtual ``byte_tool_search`` tool.
    A search invocation returns the matching full schemas as the tool result AND the matched
    tools are promoted into the live catalog for subsequent turns. Deferral never LOSES a tool
    (unlike list trimming, which it supersedes): every deferred tool stays reachable.

Safety rails: explicit ``tool_choice`` disables deferral for the named tool; error-like results
and the most recent turns never page; unknown handles return the stub digest plus a note instead
of an error; the interception loop is hop-capped. Pure functions only — wiring, storage, and the
provider loop live in services.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from byte_context_engine.engine import HANDLE_MARKER_PREFIX

VIRTUAL_RECALL_TOOL = "byte_recall"
VIRTUAL_SEARCH_TOOL = "byte_tool_search"

# Shared with the crush stub so a crushed body and a paged body carry the identical recall marker.
_STUB_PREFIX = HANDLE_MARKER_PREFIX
_ERRORish_RE = re.compile(r"(traceback|exception|\berror\b|\bfailed\b|exit code [1-9]|non-zero exit)", re.IGNORECASE)


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


@dataclass(frozen=True)
class ToolspacePolicy:
    mode: str = "shadow"  # off | shadow | active
    org_enabled: bool = True
    page_min_tokens: int = 320
    page_keep_recent: int = 2
    catalog_budget_tokens: int = 2400
    catalog_keep_top: int = 10
    max_hops: int = 3

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "org_enabled": self.org_enabled,
            "page_min_tokens": self.page_min_tokens,
            "page_keep_recent": self.page_keep_recent,
            "catalog_budget_tokens": self.catalog_budget_tokens,
            "catalog_keep_top": self.catalog_keep_top,
            "max_hops": self.max_hops,
        }


def virtual_tool_names() -> set[str]:
    return {VIRTUAL_RECALL_TOOL, VIRTUAL_SEARCH_TOOL}


def recall_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": VIRTUAL_RECALL_TOOL,
            "description": (
                "Recall the full content of a paged tool result. Earlier tool outputs in this "
                f"conversation may have been compacted into stubs like '{_STUB_PREFIX}HANDLE] ...'. "
                "Call this with the HANDLE to get the complete original content back."
            ),
            "parameters": {
                "type": "object",
                "properties": {"handle": {"type": "string", "description": f"The handle from a {_STUB_PREFIX}HANDLE] stub."}},
                "required": ["handle"],
            },
        },
    }


def tool_search_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": VIRTUAL_SEARCH_TOOL,
            "description": (
                "Search the full tool catalog. Only the most-used tools are listed inline; more "
                "tools exist. Call this with keywords describing what you need and the matching "
                "tool definitions will be returned and become available to call."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Keywords for the capability you need."}},
                "required": ["query"],
            },
        },
    }


def make_handle(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:20]


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return str(content or "")


def _is_tool_result(message: dict[str, Any]) -> bool:
    return str(message.get("role") or "") == "tool" or bool(message.get("tool_call_id"))


def page_stub(handle: str, content: str, *, kind: str = "tool_result") -> str:
    """Deterministic digest stub: head and tail lines plus size, so the model retains enough
    signal to decide whether it needs a recall."""
    lines = [line for line in content.splitlines() if line.strip()]
    head = " / ".join(lines[:2])[:200]
    tail = lines[-1][:120] if len(lines) > 3 else ""
    tokens = _approx_tokens(content)
    digest = f"{head}" + (f" ... {tail}" if tail else "")
    return (
        f"{_STUB_PREFIX}{handle}] kind={kind} size={tokens}t lines={len(lines)} digest=\"{digest}\" "
        f"(full content available via {VIRTUAL_RECALL_TOOL})"
    )


def page_candidates(
    messages: list[dict[str, Any]],
    *,
    min_tokens: int = 320,
    keep_recent: int = 2,
) -> list[dict[str, Any]]:
    """Indices of tool-result messages safe to page out: older than the last ``keep_recent``
    assistant turns, at least ``min_tokens`` big, not error-like, not already paged, and not
    referenced by the latest user turn. Returns [{index, handle, tokens, content}] oldest-first."""
    if not messages:
        return []
    assistant_positions = [i for i, m in enumerate(messages) if isinstance(m, dict) and str(m.get("role") or "") == "assistant"]
    if keep_recent <= 0:
        cutoff = len(messages)
    elif len(assistant_positions) >= keep_recent:
        cutoff = assistant_positions[-keep_recent]
    else:
        cutoff = 0  # fewer assistant turns than the keep-recent window: the whole episode is recent
    latest_user_text = ""
    for message in reversed(messages):
        if isinstance(message, dict) and str(message.get("role") or "") == "user":
            latest_user_text = _message_text(message).lower()
            break
    candidates: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if index >= cutoff or not isinstance(message, dict) or not _is_tool_result(message):
            continue
        text = _message_text(message)
        if not text or text.startswith(_STUB_PREFIX):
            continue
        tokens = _approx_tokens(text)
        if tokens < min_tokens:
            continue
        if _ERRORish_RE.search(text[:2000]):
            continue  # agents revisit errors; never page them
        first_line = text.splitlines()[0][:80].strip().lower()
        if first_line and len(first_line) >= 12 and first_line in latest_user_text:
            continue  # the latest turn references this result verbatim
        candidates.append({"index": index, "handle": make_handle(text), "tokens": tokens, "content": text})
    return candidates


def apply_paging(messages: list[dict[str, Any]], pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace paged tool results with their stubs. Non-destructive: returns a new list."""
    by_index = {int(page["index"]): page for page in pages}
    out: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        page = by_index.get(index)
        if page is None:
            out.append(message)
            continue
        replaced = dict(message)
        replaced["content"] = page_stub(str(page["handle"]), str(page["content"]))
        out.append(replaced)
    return out


def _schema_tokens(tools: list[Any]) -> int:
    return sum(_approx_tokens(json.dumps(tool, sort_keys=True, default=str)) for tool in tools or [])


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        func = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        return str(func.get("name") or tool.get("name") or "")
    return ""


def _tool_description(tool: Any) -> str:
    if isinstance(tool, dict):
        func = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        return str(func.get("description") or tool.get("description") or "")
    return ""


def defer_catalog(
    tools: list[Any],
    *,
    budget_tokens: int,
    keep_top: int,
    usage_ranks: dict[str, float] | None = None,
    pinned: set[str] | None = None,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Split an over-budget catalog into (inline_tools + search tool, deferred_tools).

    Pinned tools (named by tool_choice, the system prompt, or session promotion) always stay
    inline. The rest rank by measured usage (descending), original order as the tiebreak. An
    in-budget catalog passes through untouched. Deferral never loses a tool — everything not
    inline remains reachable through the virtual search tool."""
    tools = list(tools or [])
    total_tokens = _schema_tokens(tools)
    metrics: dict[str, Any] = {"tools_before": len(tools), "schema_tokens_before": total_tokens}
    # In-budget catalogs pass through untouched - the token budget is the only gate.
    if not tools or total_tokens <= budget_tokens:
        return tools, [], {**metrics, "status": "within_budget", "tools_inline": len(tools), "schema_tokens_after": total_tokens, "deferred": 0}
    pinned = {name for name in (pinned or set()) if name}
    ranks = usage_ranks or {}
    indexed = list(enumerate(tools))
    pinned_tools = [(i, t) for i, t in indexed if _tool_name(t) in pinned]
    rest = [(i, t) for i, t in indexed if _tool_name(t) not in pinned]
    rest.sort(key=lambda pair: (-float(ranks.get(_tool_name(pair[1]), 0.0)), pair[0]))
    inline_budget = max(1, keep_top)
    inline_pairs = pinned_tools + rest[: max(0, inline_budget - len(pinned_tools))]
    inline_indices = {i for i, _ in inline_pairs}
    inline = [t for i, t in sorted(inline_pairs, key=lambda pair: pair[0])]
    deferred = [t for i, t in indexed if i not in inline_indices]
    inline_with_search = [*inline, tool_search_schema()]
    return inline_with_search, deferred, {
        **metrics,
        "status": "deferred",
        "tools_inline": len(inline),
        "deferred": len(deferred),
        "schema_tokens_after": _schema_tokens(inline_with_search),
        # Projected, not realized: deferred tools stay reachable via the search tool and are
        # re-injected on a later turn when searched, so this is the THIS-TURN payload reduction,
        # not a session-net saving. Provisional flag keeps any consumer from booking it as proven.
        "schema_tokens_saved": max(0, total_tokens - _schema_tokens(inline_with_search)),
        "schema_tokens_saved_provisional": True,
    }


def search_deferred(query: str, deferred_tools: list[Any], *, limit: int = 5) -> list[Any]:
    """Lexical match over deferred tool names + descriptions. Deterministic ranking."""
    terms = {t for t in re.findall(r"[a-z0-9_]{2,}", (query or "").lower())}
    if not terms:
        return []
    scored: list[tuple[float, int, Any]] = []
    for index, tool in enumerate(deferred_tools or []):
        haystack = f"{_tool_name(tool)} {_tool_description(tool)}".lower()
        words = set(re.findall(r"[a-z0-9_]{2,}", haystack))
        overlap = len(terms & words)
        name_bonus = 2.0 if terms & set(re.findall(r"[a-z0-9_]{2,}", _tool_name(tool).lower())) else 0.0
        if overlap + name_bonus > 0:
            scored.append((overlap + name_bonus, index, tool))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [tool for _, _, tool in scored[: max(1, limit)]]


def parse_virtual_calls(tool_calls: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a model tool_calls block into (virtual, real). Tolerates both OpenAI-shape
    ({function:{name,arguments}}) and flat ({name, arguments}) entries."""
    virtual: list[dict[str, Any]] = []
    real: list[dict[str, Any]] = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            real.append(call)
            continue
        func = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(func.get("name") or "")
        (virtual if name in virtual_tool_names() else real).append(call)
    return virtual, real


def call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    func = call.get("function") if isinstance(call.get("function"), dict) else call
    raw = func.get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(str(raw or "{}"))
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def render_recall_result(content: str | None, handle: str) -> str:
    if content:
        return content
    return f"[byte-recall-miss] No paged content found for handle '{handle}'. The stub digest in the conversation is all that is available; continue without it."


def render_search_result(matches: list[Any]) -> str:
    if not matches:
        return json.dumps({"matched_tools": [], "note": "No catalog tools matched; rephrase with different keywords."})
    return json.dumps({"matched_tools": matches, "note": "These tools are now available to call directly."}, default=str)
