from __future__ import annotations

import contextlib
import hashlib
import itertools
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

# The MCP revision this client speaks. Offered in `initialize`; the server may negotiate
# down to an older revision, which we then echo back on every subsequent request via the
# MCP-Protocol-Version header for the life of the session.
_PROTOCOL_VERSION = "2025-06-18"

# Hard cap on tools/list pagination so a misbehaving server that keeps returning a fresh
# nextCursor can never spin the gateway in a loop.
_MAX_TOOL_PAGES = 16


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
class _McpSession:
    """Negotiated per-server protocol state.

    sessionless=True records a server that REJECTED `initialize` (a pre-handshake or
    non-conforming server): we keep talking to it exactly the way this client always
    has — bare JSON-RPC, no session headers — so a working integration can never get
    worse from the handshake. degrade_reason keeps the why for diagnostics.
    """

    protocol_version: str = _PROTOCOL_VERSION
    session_id: str = ""
    sessionless: bool = False
    degrade_reason: str = ""


@dataclass(slots=True)
class _Cached:
    value: Any
    expires_at: float


def _args_hash(name: str, arguments: Any) -> str:
    blob = json.dumps({"n": name, "a": arguments}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _tenant_key(server: McpServer) -> str:
    """Cache key that binds a server to the CALLER's identity, not just its URL. server.headers
    carries the resolved per-org MCP auth (the manager builds one McpServer per org with that org's
    own credentials), so hashing url + auth headers gives one namespace per (org, server) pair. Two
    orgs on the same URL never share a negotiated session or tool catalog, and a credential rotation
    forces a fresh initialize. Tenant isolation must not rest on URL alone (P0)."""
    auth = sorted((k.lower(), v) for k, v in (server.headers or {}).items())
    blob = json.dumps({"u": server.url, "h": auth}, sort_keys=True, ensure_ascii=False, default=str)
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


def _parse_rpc(resp: httpx.Response, request_id: int) -> dict[str, Any]:
    ctype = resp.headers.get("content-type", "")
    text = resp.text
    if "text/event-stream" in ctype:
        # Streamable-HTTP servers may interleave notifications (progress, logging) and
        # server-to-client requests with the response on one SSE body. Parse EVERY data
        # frame and answer with the frame whose id matches OUR request — the old
        # first-frame-only parse returned whatever arrived first (usually a progress
        # notification) and silently dropped the real result.
        fallback: dict[str, Any] | None = None
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                frame = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(frame, dict):
                continue
            if "method" in frame:
                continue  # notification or server-side request — never our answer
            if "result" not in frame and "error" not in frame:
                continue
            if str(frame.get("id")) == str(request_id):
                return frame
            if fallback is None:
                fallback = frame
        if fallback is not None:
            # Defensive: a server that echoes an id of a different shape (e.g. a string)
            # still gets its lone response honored rather than dropped.
            return fallback
        raise McpError("BYTE_MCP_RESPONSE_INVALID")
    try:
        data = resp.json()
    except Exception as exc:
        raise McpError("BYTE_MCP_RESPONSE_INVALID") from exc
    return data if isinstance(data, dict) else {"result": data}


class McpClient:
    """MCP client over streamable HTTP (JSON-RPC 2.0). Speaks the full protocol per server:
    initialize → notifications/initialized, then Mcp-Session-Id + MCP-Protocol-Version on
    every subsequent request (a server that rejects initialize degrades to the legacy
    sessionless mode it always worked in). Caches tools/list and deterministic tools/call
    results in-process with a TTL. Safe to share across requests.
    """

    def __init__(self, *, tools_ttl: float = 300.0, result_ttl: float = 300.0, timeout: float = 30.0, transport: Any = None) -> None:
        self._tools: dict[str, _Cached] = {}
        self._results: dict[str, _Cached] = {}
        self._sessions: dict[str, _McpSession] = {}
        self._ids = itertools.count(1)  # monotonic JSON-RPC request ids, never reused
        self._tools_ttl = max(1.0, tools_ttl)
        self._result_ttl = max(1.0, result_ttl)
        self._timeout = timeout
        self._transport = transport  # for tests; httpx.AsyncClient(transport=None) is the live default
        self.stats: dict[str, int] = {"tools_list_hits": 0, "tools_list_miss": 0, "result_hits": 0, "result_miss": 0}

    # --- transport + protocol session ------------------------------------------------
    def _base_headers(self, server: McpServer) -> dict[str, str]:
        return {"content-type": "application/json", "accept": "application/json, text/event-stream", **(server.headers or {})}

    def _session_headers(self, server: McpServer, session: _McpSession) -> dict[str, str]:
        headers = self._base_headers(server)
        if not session.sessionless:
            headers["MCP-Protocol-Version"] = session.protocol_version
            if session.session_id:
                headers["Mcp-Session-Id"] = session.session_id
        return headers

    async def _send(self, server: McpServer, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                return await client.post(server.url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise McpError("BYTE_MCP_UNREACHABLE", str(exc)[:200]) from exc

    async def _ensure_session(self, server: McpServer) -> _McpSession:
        """Initialize-once per server: negotiate the protocol version, capture the
        Mcp-Session-Id the server issued, and confirm with notifications/initialized.
        A server that rejects initialize (HTTP error, JSON-RPC error, or garbage) is
        recorded sessionless and served exactly as before the handshake existed; an
        UNREACHABLE server propagates loudly (down is not the same as pre-protocol)."""
        tenant = _tenant_key(server)
        existing = self._sessions.get(tenant)
        if existing is not None:
            return existing
        request_id = next(self._ids)
        body = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "byte-gateway", "version": "1.0"},
            },
        }
        resp = await self._send(server, body, self._base_headers(server))
        session = _McpSession()
        if resp.status_code >= 400:
            session.sessionless = True
            session.degrade_reason = f"initialize_http_{resp.status_code}"
        else:
            try:
                data = _parse_rpc(resp, request_id)
            except McpError as exc:
                data = {"error": {"code": exc.code}}
            if data.get("error"):
                session.sessionless = True
                session.degrade_reason = "initialize_rejected"
            else:
                result = data.get("result") if isinstance(data.get("result"), dict) else {}
                session.protocol_version = str(result.get("protocolVersion") or _PROTOCOL_VERSION)
                session.session_id = resp.headers.get("mcp-session-id", "")
        self._sessions[tenant] = session
        if not session.sessionless:
            # Handshake confirmation (a JSON-RPC notification: no id, no reply expected).
            # Best-effort: a server that dislikes it still has a valid negotiated session.
            with contextlib.suppress(McpError):
                await self._send(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}, self._session_headers(server, session))
        return session

    async def _rpc(self, server: McpServer, method: str, params: dict[str, Any], *, _reinit_allowed: bool = True) -> Any:
        session = await self._ensure_session(server)
        request_id = next(self._ids)
        body = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        resp = await self._send(server, body, self._session_headers(server, session))
        if resp.status_code in (401, 404) and not session.sessionless and _reinit_allowed:
            # An expired/revoked session commonly answers 404 (or 401). Drop the session,
            # re-initialize once, and replay the call; a second failure surfaces normally.
            self._sessions.pop(_tenant_key(server), None)
            return await self._rpc(server, method, params, _reinit_allowed=False)
        if resp.status_code >= 400:
            raise McpError("BYTE_MCP_REQUEST_FAILED", resp.text[:300])
        data = _parse_rpc(resp, request_id)
        if data.get("error"):
            raise McpError("BYTE_MCP_RPC_ERROR", json.dumps(data["error"], default=str)[:300])
        return data.get("result")

    # --- tool discovery --------------------------------------------------------------
    async def list_tools_raw(self, server: McpServer, *, use_cache: bool = True) -> list[dict[str, Any]]:
        now = time.time()
        # Org-scope the tools/list cache (tenant_key folds the per-org auth headers in): a server can
        # return a principal-scoped catalog, so org B must never read org A's cached tool set.
        tenant = _tenant_key(server)
        cached = self._tools.get(tenant)
        if use_cache and cached and cached.expires_at > now:
            self.stats["tools_list_hits"] += 1
            return cached.value
        self.stats["tools_list_miss"] += 1
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _page in range(_MAX_TOOL_PAGES):
            # Paginated discovery: follow nextCursor until the server stops returning one
            # (the old single-shot call silently dropped every tool past page one).
            result = await self._rpc(server, "tools/list", {"cursor": cursor} if cursor else {})
            page = result.get("tools") if isinstance(result, dict) else []
            if isinstance(page, list):
                tools.extend(t for t in page if isinstance(t, dict))
            cursor = result.get("nextCursor") if isinstance(result, dict) else None
            if not cursor:
                break
        self._tools[tenant] = _Cached(tools, now + self._tools_ttl)
        return tools

    async def list_tools_openai(self, server: McpServer, *, use_cache: bool = True) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tool in await self.list_tools_raw(server, use_cache=use_cache):
            name = str(tool.get("name") or "")
            if not name:
                continue
            raw_schema = tool.get("inputSchema")
            schema_ok = isinstance(raw_schema, dict) and raw_schema.get("type") == "object"
            function: dict[str, Any] = {
                "name": mcp_tool_name(server.name, name),
                "description": str(tool.get("description") or ""),
                # A malformed inputSchema (missing, non-dict, or not a JSON-Schema object —
                # providers reject those outright) is replaced with the empty-object schema
                # and the substitution is MARKED so the agentic layer knows the arguments
                # contract is not the server's own.
                "parameters": raw_schema if schema_ok else {"type": "object", "properties": {}},
            }
            if not schema_ok:
                function["x_byte_schema_sanitized"] = True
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
        # Org-scope the per-process result cache so one tenant can never read another tenant's
        # cached tool output. tenant_key folds the per-org auth in (a credential rotation gets a
        # fresh entry); org_id stays in the key as belt-and-suspenders. Defaults to 0 for back-compat.
        key = f"{org_id}::{_tenant_key(server)}::{_args_hash(tool, arguments)}"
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
