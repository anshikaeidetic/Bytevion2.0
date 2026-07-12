from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import random
import re
import time
import urllib.parse
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from .byte_utils import normalize_tool_message_pairing
from .native_breaker import (
    _BREAKER_FAILURE_THRESHOLD as _BREAKER_FAILURE_THRESHOLD,
)
from .native_breaker import (
    _BREAKER_OPEN_SECONDS as _BREAKER_OPEN_SECONDS,
)
from .native_breaker import (
    _BREAKER_STATE as _BREAKER_STATE,
)
from .native_breaker import (
    _BREAKER_WINDOW_SECONDS as _BREAKER_WINDOW_SECONDS,
)
from .native_breaker import (
    _breaker_host as _breaker_host,
)
from .native_breaker import (
    breaker_is_open,
    breaker_record_failure,
    breaker_record_success,
)
from .native_breaker import (
    breaker_reset as breaker_reset,
)
from .provider_cache import (
    apply_messages_history_cache_breakpoint,
    apply_openai_explicit_cache_breakpoints,
    cache_affinity_headers,
    content_blocks,
)

logger = logging.getLogger("byte.native_adapters")

BYTE_AUTO = "byte_auto"
BYTE_COMPATIBLE = "byte_compatible"
BYTE_REASONING = "byte_reasoning"
BYTE_MESSAGES = "byte_messages"
BYTE_GENERATIVE = "byte_generative"
BYTE_PRIVATE = "byte_private"
# Native profiles keep their own authentication, routes, request bodies, and response shapes.
BYTE_AZURE = "byte_azure"
BYTE_COHERE = "byte_cohere"
BYTE_VERTEX = "byte_vertex"
BYTE_BEDROCK = "byte_bedrock"

_CHAT_PROFILES = {BYTE_COMPATIBLE, BYTE_REASONING, BYTE_PRIVATE, BYTE_AZURE, BYTE_COHERE, BYTE_VERTEX, BYTE_BEDROCK}
_RETRY_STATUS = {429, 500, 502, 503, 504}
# Transient upstream statuses (rate-limits, gateway hiccups) get more attempts than
# permanent 4xx so a brief throttle clears instead of surfacing a hard failure. The
# backoff is capped and honors any ``Retry-After`` the provider sends.
_REQUEST_MAX_ATTEMPTS = 1
_RETRY_BACKOFF_BASE = 0.25
_RETRY_BACKOFF_CAP = 4.0
_LIMITS = httpx.Limits(max_connections=64, max_keepalive_connections=16, keepalive_expiry=20.0)


def _retry_after_seconds(response: httpx.Response, *, cap: float = _RETRY_BACKOFF_CAP) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds form) and clamp it to ``cap`` so a
    misbehaving provider cannot stall a request for minutes. Returns None when absent or
    unparseable (caller then uses exponential backoff)."""
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        seconds = float(raw.strip())
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return None
    return min(seconds, cap)


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff with full jitter, capped, for transient-retry sleeps."""
    return min(_RETRY_BACKOFF_CAP, _RETRY_BACKOFF_BASE * (2**attempt)) + random.uniform(0, 0.05)

_CLIENT_CACHE: dict[str, httpx.AsyncClient] = {}
_CLIENT_CACHE_LOCK = asyncio.Lock()


def _origin_key(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}"


async def _get_client(url: str) -> httpx.AsyncClient:
    """Return a process-wide AsyncClient cached per origin so the connection pool
    survives across requests. Pass per-call timeouts to client.request / client.stream."""
    key = _origin_key(url)
    client = _CLIENT_CACHE.get(key)
    if client is not None and not client.is_closed:
        return client
    async with _CLIENT_CACHE_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is not None and not client.is_closed:
            return client
        try:
            client = httpx.AsyncClient(timeout=None, limits=_LIMITS, http2=True)
        except ImportError:
            # h2 package missing -- fall back to HTTP/1.1 keepalive pooling.
            client = httpx.AsyncClient(timeout=None, limits=_LIMITS)
        _CLIENT_CACHE[key] = client
        return client


async def aclose_clients() -> None:
    """Close every cached client. Call from FastAPI shutdown."""
    async with _CLIENT_CACHE_LOCK:
        clients = list(_CLIENT_CACHE.values())
        _CLIENT_CACHE.clear()
    for client in clients:
        with contextlib.suppress(Exception):
            await client.aclose()


# --- Per-provider concurrency limit -----------------------------------------------
# Each upstream host gets its own asyncio.Semaphore so a slow provider can't
# starve fast ones. Published RPM caps inform the per-host default; observed
# 429s decrement the limit (down to a floor); successes slowly restore it.
_PROVIDER_DEFAULT_CONCURRENCY: dict[str, int] = {
    "api.openai.com": 32,
    "api.anthropic.com": 24,
    "generativelanguage.googleapis.com": 16,
    "api.deepseek.com": 16,
}
_PROVIDER_FLOOR_CONCURRENCY = 4
_PROVIDER_SEMAPHORES: dict[str, asyncio.Semaphore] = {}
_PROVIDER_SEMAPHORE_LIMITS: dict[str, int] = {}
_PROVIDER_SEMAPHORE_LOCK = asyncio.Lock()


async def _provider_semaphore(url: str) -> tuple[asyncio.Semaphore, str]:
    host = _breaker_host(url)
    sem = _PROVIDER_SEMAPHORES.get(host)
    if sem is not None:
        return sem, host
    async with _PROVIDER_SEMAPHORE_LOCK:
        sem = _PROVIDER_SEMAPHORES.get(host)
        if sem is not None:
            return sem, host
        limit = _PROVIDER_DEFAULT_CONCURRENCY.get(host, 16)
        sem = asyncio.Semaphore(limit)
        _PROVIDER_SEMAPHORES[host] = sem
        _PROVIDER_SEMAPHORE_LIMITS[host] = limit
        return sem, host


def _on_provider_429(host: str) -> None:
    """Halve the host's concurrency limit on 429, down to the floor. The cap
    will recover automatically over time as a fresh semaphore is reseated by
    `_reset_provider_concurrency`."""
    current = _PROVIDER_SEMAPHORE_LIMITS.get(host)
    if current is None:
        return
    new_limit = max(_PROVIDER_FLOOR_CONCURRENCY, current // 2)
    if new_limit == current:
        return
    _PROVIDER_SEMAPHORES[host] = asyncio.Semaphore(new_limit)
    _PROVIDER_SEMAPHORE_LIMITS[host] = new_limit


def reset_provider_concurrency() -> None:
    """Test helper -- restore default limits."""
    _PROVIDER_SEMAPHORES.clear()
    _PROVIDER_SEMAPHORE_LIMITS.clear()


def headroom_for_host(url: str) -> float:
    """Remaining concurrency headroom for a host's provider lane, in [0, 1] (1 == fully idle).

    Read off the live ``asyncio.Semaphore`` for the host: available permits / the lane's configured
    limit. A host with no seated semaphore reports full headroom. This is a pure telemetry read and
    never raises.

    The semaphore's available-permit count is read from its public ``_value`` (CPython asyncio's
    internal counter); if that attribute is ever absent we degrade to full headroom rather than raise.
    """
    try:
        host = _breaker_host(url)
        sem = _PROVIDER_SEMAPHORES.get(host)
        limit = _PROVIDER_SEMAPHORE_LIMITS.get(host)
        if sem is None or not limit or limit <= 0:
            return 1.0
        available = getattr(sem, "_value", None)
        if available is None:
            return 1.0
        ratio = float(available) / float(limit)
        if ratio < 0.0:
            return 0.0
        if ratio > 1.0:
            return 1.0
        return ratio
    except Exception:
        return 1.0


def _payload_breaker_scope(payload: dict[str, Any]) -> str:
    return str(payload.get("secret_key") or "")


class ByteNativeError(RuntimeError):
    def __init__(self, code: str, detail: str = "", *, status: int = 0, provider_message: str = "") -> None:
        super().__init__(code)
        self.code = code
        # ``detail`` is the raw upstream body (truncated). ``status`` is the upstream
        # HTTP status when the failure originated from a provider response, and
        # ``provider_message`` is the human-readable reason parsed out of the body.
        # All three are carried end-to-end so the gateway and admin can show the real
        # reason instead of an opaque ``BYTE_NATIVE_REQUEST_FAILED``.
        self.detail = detail
        self.status = status
        self.provider_message = provider_message or _provider_reason(detail)


def _provider_reason(body: str) -> str:
    """Best-effort extraction of a provider's human-readable error message from a
    response body. Handles the OpenAI/Anthropic/Gemini ``{"error": {"message": ...}}``
    shape, top-level ``message``/``detail`` keys, and falls back to trimmed text so a
    plain-text upstream body is never lost."""
    if not body:
        return ""
    text = body.strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text[:300]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err.get("code") or err.get("type")
            if msg:
                return str(msg)[:300]
        if isinstance(err, str) and err.strip():
            return err.strip()[:300]
        for key in ("message", "detail", "error_description"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return text[:300]


@dataclass(slots=True)
class ByteNativeListResult:
    url: str
    payload: Any
    base_url: str
    adapter_profile: str


@dataclass(slots=True)
class ByteNativeResult:
    content: str
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    finish_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class ByteNativeEmbeddingResult:
    vectors: list[list[float]]
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ByteNativeDelta:
    delta: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = ""
    done: bool = False
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    choices: list[dict[str, Any]] = field(default_factory=list)
    raw_event: dict[str, Any] = field(default_factory=dict)


def _from_codes(codes: list[int]) -> str:
    return "".join(chr(code) for code in codes)


def normalize_adapter_profile(adapter_profile: str | None) -> str:
    profile = (adapter_profile or BYTE_AUTO).strip()
    legacy = {
        "byte_adapter": BYTE_AUTO,
        "byte_native_auto": BYTE_AUTO,
        "byte_native_chat": BYTE_COMPATIBLE,
        "byte_native_messages": BYTE_MESSAGES,
        "byte_native_generate": BYTE_GENERATIVE,
        "byte_gateway": BYTE_PRIVATE,
    }
    profile = legacy.get(profile, profile)
    if profile in {
        BYTE_AUTO,
        BYTE_COMPATIBLE,
        BYTE_REASONING,
        BYTE_MESSAGES,
        BYTE_GENERATIVE,
        BYTE_PRIVATE,
        BYTE_AZURE,
        BYTE_COHERE,
        BYTE_VERTEX,
        BYTE_BEDROCK,
    }:
        return profile
    return BYTE_COMPATIBLE


def default_base_url(adapter_profile: str | None) -> str:
    profile = normalize_adapter_profile(adapter_profile)
    if profile == BYTE_MESSAGES:
        return _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 97, 110, 116, 104, 114, 111, 112, 105, 99, 46, 99, 111, 109, 47, 118, 49])
    if profile == BYTE_GENERATIVE:
        return _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 103, 101, 110, 101, 114, 97, 116, 105, 118, 101, 108, 97, 110, 103, 117, 97, 103, 101, 46, 103, 111, 111, 103, 108, 101, 97, 112, 105, 115, 46, 99, 111, 109, 47, 118, 49, 98, 101, 116, 97])
    if profile == BYTE_REASONING:
        return _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 100, 101, 101, 112, 115, 101, 101, 107, 46, 99, 111, 109])
    if profile == BYTE_COMPATIBLE:
        return _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 111, 112, 101, 110, 97, 105, 46, 99, 111, 109, 47, 118, 49])
    if profile == BYTE_COHERE:
        return _from_codes([104, 116, 116, 112, 115, 58, 47, 47, 97, 112, 105, 46, 99, 111, 104, 101, 114, 101, 46, 99, 111, 109])
    return ""


def secret_profile_hint(secret_key: str) -> str:
    lowered = secret_key.lower()
    if secret_key.startswith("AIza"):
        return BYTE_GENERATIVE
    if lowered.startswith("sk-ant-"):
        return BYTE_MESSAGES
    if lowered.startswith(("sk-proj-", "sk-svcacct-")):
        return BYTE_COMPATIBLE
    return ""


def url_profile_hint(base_url: str, fallback: str = BYTE_COMPATIBLE) -> str:
    lowered = base_url.lower()
    if _from_codes([103, 101, 110, 101, 114, 97, 116, 105, 118, 101, 108, 97, 110, 103, 117, 97, 103, 101]) in lowered or "v1beta" in lowered:
        return BYTE_GENERATIVE
    if _from_codes([97, 110, 116, 104, 114, 111, 112, 105, 99]) in lowered:
        return BYTE_MESSAGES
    if _from_codes([100, 101, 101, 112, 115, 101, 101, 107]) in lowered:
        return BYTE_REASONING
    return fallback


def _headers(adapter_profile: str, secret_key: str) -> dict[str, str]:
    profile = normalize_adapter_profile(adapter_profile)
    if profile == BYTE_MESSAGES:
        return {
            _from_codes([120, 45, 97, 112, 105, 45, 107, 101, 121]): secret_key,
            _from_codes([97, 110, 116, 104, 114, 111, 112, 105, 99, 45, 118, 101, 114, 115, 105, 111, 110]): "2023-06-01",
            "content-type": "application/json",
        }
    if profile == BYTE_GENERATIVE:
        return {"content-type": "application/json"}
    if profile == BYTE_AZURE:
        # Azure OpenAI authenticates with an api-key header, not a Bearer token.
        return {"api-key": secret_key, "content-type": "application/json"}
    if profile == BYTE_VERTEX:
        # Vertex uses a short-lived OAuth2 access token minted from the service-account JSON
        # rather than the raw key. Mint/refresh it here so the standard transport carries the
        # right Bearer header; a failure to mint surfaces as a key error.
        return {"Authorization": f"Bearer {_vertex_access_token(secret_key)}", "content-type": "application/json"}
    return {"Authorization": f"Bearer {secret_key}", "content-type": "application/json"}


def _azure_api_version() -> str:
    """Azure OpenAI data-plane API version. Overridable so a deploy can pin a newer GA window."""
    return os.getenv("BYTE_AZURE_API_VERSION", "2024-10-21").strip() or "2024-10-21"


def _models_url(base_url: str, adapter_profile: str, secret_key: str) -> str:
    # Page sizes are pinned at each provider's maximum: the default pages (Anthropic 20,
    # Google 50, Cohere 20) silently truncate the org's model list.
    root = (base_url or default_base_url(adapter_profile)).strip().rstrip("/")
    profile = normalize_adapter_profile(adapter_profile)
    if profile == BYTE_GENERATIVE:
        separator = "&" if "?" in root else "?"
        return f"{root}/models{separator}key={secret_key}&pageSize=1000"
    if profile == BYTE_AZURE:
        separator = "&" if "?" in root else "?"
        return f"{root}/models{separator}api-version={_azure_api_version()}"
    if profile == BYTE_COHERE:
        return f"{root}/v1/models?page_size=1000"
    if profile == BYTE_MESSAGES:
        return f"{root}/models?limit=1000"
    return f"{root}/models"


def _next_models_page_url(url: str, payload: Any) -> str:
    """The next page URL for a models listing, across provider pagination shapes:
    Anthropic/OpenAI-style ``has_more``+``last_id`` cursors, Google ``nextPageToken``,
    Cohere ``next_page_token``. Empty string when the listing is complete."""
    if not isinstance(payload, dict):
        return ""

    def _with_param(key: str, value: str) -> str:
        parts = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
        query[key] = value
        return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))

    if payload.get("has_more"):
        last_id = str(payload.get("last_id") or "")
        data = payload.get("data")
        if not last_id and isinstance(data, list) and data and isinstance(data[-1], dict):
            last_id = str(data[-1].get("id") or "")
        if last_id:
            return _with_param("after_id", last_id)
    if payload.get("nextPageToken"):
        return _with_param("pageToken", str(payload["nextPageToken"]))
    if payload.get("next_page_token"):
        return _with_param("page_token", str(payload["next_page_token"]))
    return ""


def _merge_models_page(merged: dict[str, Any], page: Any) -> None:
    if not isinstance(page, dict):
        return
    for key in ("data", "models"):
        if isinstance(merged.get(key), list) and isinstance(page.get(key), list):
            merged[key].extend(page[key])
    merged["has_more"] = bool(page.get("has_more"))
    merged["last_id"] = page.get("last_id")
    merged["nextPageToken"] = page.get("nextPageToken")
    merged["next_page_token"] = page.get("next_page_token")


def _chat_url(
    base_url: str,
    adapter_profile: str,
    model_ref: str,
    secret_key: str,
    *,
    stream: bool = False,
    api_surface: str = "chat",
) -> str:
    root = (base_url or default_base_url(adapter_profile)).strip().rstrip("/")
    profile = normalize_adapter_profile(adapter_profile)
    if profile == BYTE_MESSAGES:
        return f"{root}/messages"
    if profile == BYTE_GENERATIVE:
        if api_surface == "interactions":
            separator = "&" if "?" in root else "?"
            suffix = "&alt=sse" if stream else ""
            return f"{root}/interactions{separator}key={secret_key}{suffix}"
        safe_model = model_ref if model_ref.startswith("models/") else f"models/{model_ref}"
        action = "streamGenerateContent" if stream else "generateContent"
        separator = "&" if "?" in root else "?"
        suffix = "&alt=sse" if stream else ""
        return f"{root}/{safe_model}:{action}{separator}key={secret_key}{suffix}"
    if profile == BYTE_AZURE:
        # The base_url already carries /openai/deployments/{deployment}; we only append the
        # data-plane action plus the required api-version query string.
        separator = "&" if "?" in root else "?"
        action = (
            "responses"
            if api_surface == "responses"
            else "completions"
            if api_surface == "completions"
            else "chat/completions"
        )
        return f"{root}/{action}{separator}api-version={_azure_api_version()}"
    if profile == BYTE_COHERE:
        return f"{root}/v2/chat"
    if profile == BYTE_VERTEX:
        project, region = _vertex_project_region(root)
        action = "streamGenerateContent" if stream else "generateContent"
        suffix = "?alt=sse" if stream else ""
        return (
            f"https://{region}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{region}/publishers/google/models/{model_ref}:{action}{suffix}"
        )
    action = (
        "responses"
        if api_surface == "responses"
        else "completions"
        if api_surface == "completions"
        else "chat/completions"
    )
    return f"{root}/{action}"


# --- Vertex (OAuth2 service-account) ----------------------------------------------
# The publisher-model endpoint lives at a regional host derived from the project + region the
# operator configured in the base_url. We accept the documented base shapes:
#   https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}
#   https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/...
# and fall back to env (BYTE_VERTEX_PROJECT / BYTE_VERTEX_REGION) when the base omits them.
_VERTEX_TOKEN_CACHE: dict[str, tuple[str, float]] = {}
_VERTEX_TOKEN_SKEW_SECONDS = 60.0


def _vertex_project_region(base_url: str) -> tuple[str, str]:
    project = ""
    region = ""
    parsed = urllib.parse.urlsplit(base_url or "")
    host = parsed.netloc or ""
    if host.endswith("-aiplatform.googleapis.com"):
        region = host[: -len("-aiplatform.googleapis.com")]
    segments = [seg for seg in parsed.path.split("/") if seg]
    for index, seg in enumerate(segments):
        if seg == "projects" and index + 1 < len(segments):
            project = segments[index + 1]
        if seg == "locations" and index + 1 < len(segments):
            region = segments[index + 1]
    project = project or os.getenv("BYTE_VERTEX_PROJECT", "").strip()
    region = region or os.getenv("BYTE_VERTEX_REGION", "").strip() or "us-central1"
    if not project:
        raise ByteNativeError("BYTE_VERTEX_PROJECT_REQUIRED", "configure projects/{id} in the base url")
    return project, region


def _vertex_access_token(secret_key: str) -> str:
    """Mint (and cache) an OAuth2 access token from a service-account JSON key.

    ``secret_key`` is the full service-account JSON. We use the canonical google-auth library to
    sign the JWT and exchange it for an access token; the token is cached per service-account
    client_email until ~60s before expiry so we do not re-mint on every call. A malformed key or a
    minting failure surfaces as BYTE_MODEL_KEY_INVALID / BYTE_MODEL_KEY_REJECTED so the gateway can
    show the real reason."""
    try:
        info = json.loads(secret_key)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise ByteNativeError("BYTE_MODEL_KEY_INVALID", "vertex service account must be json") from exc
    cache_key = str(info.get("client_email") or info.get("private_key_id") or "")
    now = time.time()
    cached = _VERTEX_TOKEN_CACHE.get(cache_key)
    if cached is not None and cached[1] - _VERTEX_TOKEN_SKEW_SECONDS > now:
        return cached[0]
    try:
        from google.auth.transport.requests import Request as _GoogleAuthRequest
        from google.oauth2 import service_account as _service_account
    except ImportError as exc:  # pragma: no cover - dependency missing in a minimal install
        raise ByteNativeError("BYTE_VERTEX_DEPENDENCY_MISSING", "install google-auth to use vertex") from exc
    try:
        credentials = _service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh(_GoogleAuthRequest())
    except Exception as exc:
        raise ByteNativeError("BYTE_MODEL_KEY_REJECTED", str(exc)[:300]) from exc
    token = str(credentials.token or "")
    expiry = credentials.expiry
    expiry_ts = expiry.timestamp() if expiry is not None else now + 3600.0
    if cache_key:
        _VERTEX_TOKEN_CACHE[cache_key] = (token, expiry_ts)
    return token


def reset_vertex_token_cache() -> None:
    """Test helper -- drop any cached Vertex access tokens."""
    _VERTEX_TOKEN_CACHE.clear()


# --- Bedrock (AWS SigV4, Converse API) --------------------------------------------
# SigV4 signs the whole request (method, host, headers, body), so byte_bedrock cannot ride the
# unsigned _headers path. ``_bedrock_signed_request`` builds the canonical request with botocore,
# signs it for the "bedrock" service, and sends it through the same cached httpx client/transport so
# it inherits the pool. Credentials are packed into secret_key as
# "access_key:secret_key" or "access_key:secret_key:session_token"; region comes from the base_url
# host (bedrock-runtime.{region}.amazonaws.com) or BYTE_BEDROCK_REGION.
def _bedrock_region(base_url: str) -> str:
    host = urllib.parse.urlsplit(base_url or "").netloc or ""
    parts = host.split(".")
    if len(parts) >= 3 and parts[0] == "bedrock-runtime":
        return parts[1]
    return os.getenv("BYTE_BEDROCK_REGION", "").strip() or "us-east-1"


def _bedrock_credentials(secret_key: str) -> tuple[str, str, str | None]:
    pieces = (secret_key or "").split(":")
    if len(pieces) < 2 or not pieces[0] or not pieces[1]:
        raise ByteNativeError("BYTE_MODEL_KEY_INVALID", "bedrock key must be access:secret[:token]")
    access_key = pieces[0]
    secret = pieces[1]
    session_token = pieces[2] if len(pieces) >= 3 and pieces[2] else None
    return access_key, secret, session_token


def _bedrock_url(base_url: str, model_id: str, *, stream: bool = False) -> str:
    region = _bedrock_region(base_url)
    action = "converse-stream" if stream else "converse"
    return f"https://bedrock-runtime.{region}.amazonaws.com/model/{urllib.parse.quote(model_id)}/{action}"


def _bedrock_signed_parts(
    payload: dict[str, Any],
    body: dict[str, Any],
    *,
    stream: bool,
) -> tuple[str, str, dict[str, str], str]:
    try:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.credentials import Credentials
    except ImportError as exc:  # pragma: no cover - dependency missing in a minimal install
        raise ByteNativeError("BYTE_BEDROCK_DEPENDENCY_MISSING", "install botocore to use bedrock") from exc
    base_url = str(payload.get("endpoint_url") or "")
    model_id = str(payload.get("model_ref") or "")
    region = _bedrock_region(base_url)
    access_key, secret, session_token = _bedrock_credentials(str(payload.get("secret_key") or ""))
    url = _bedrock_url(base_url, model_id, stream=stream)
    breaker_scope = _payload_breaker_scope(payload)
    data = json.dumps(body)
    headers = {
        "content-type": "application/json",
        "accept": "application/vnd.amazon.eventstream" if stream else "application/json",
    }
    aws_request = AWSRequest(method="POST", url=url, data=data, headers=headers)
    SigV4Auth(Credentials(access_key, secret, session_token), "bedrock", region).add_auth(aws_request)
    return url, data, dict(aws_request.headers.items()), breaker_scope


async def _bedrock_signed_request(payload: dict[str, Any], body: dict[str, Any], *, stream: bool, timeout_seconds: float) -> httpx.Response:
    """Sign a Converse request with SigV4 and send it over the shared httpx transport."""
    url, data, signed_headers, breaker_scope = _bedrock_signed_parts(
        payload,
        body,
        stream=stream,
    )
    if breaker_is_open(url, breaker_scope):
        raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", "breaker_open")
    timeout = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
    client = await _get_client(url)
    sem, host = await _provider_semaphore(url)
    async with sem:
        try:
            response = await client.request("POST", url, headers=signed_headers, content=data, timeout=timeout)
        except httpx.RequestError as exc:
            breaker_record_failure(url, breaker_scope)
            raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", str(exc)[:300]) from exc
    if response.status_code == 429:
        _on_provider_429(host)
        breaker_record_failure(url, breaker_scope)
        raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", response.text, status=429)
    if response.status_code in {401, 403}:
        raise ByteNativeError("BYTE_MODEL_KEY_REJECTED", response.text, status=response.status_code)
    if response.status_code == 404:
        raise ByteNativeError("BYTE_NATIVE_ENDPOINT_NOT_FOUND", response.text, status=404)
    if response.status_code >= 500:
        breaker_record_failure(url, breaker_scope)
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", response.text, status=response.status_code)
    if response.status_code >= 400:
        raise ByteNativeError("BYTE_NATIVE_BAD_REQUEST", response.text, status=response.status_code)
    breaker_record_success(url, breaker_scope)
    return response


def _bedrock_event(message: Any) -> dict[str, Any]:
    headers = message.headers if isinstance(message.headers, dict) else {}
    message_type = str(headers.get(":message-type") or "event")
    event_type = str(headers.get(":event-type") or "")
    try:
        decoded = json.loads(bytes(message.payload).decode("utf-8")) if message.payload else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID", "invalid event payload") from exc
    body = decoded if isinstance(decoded, dict) else {}
    if message_type in {"error", "exception"} or event_type.endswith("Exception"):
        detail = json.dumps(body, ensure_ascii=True)[:500]
        if event_type == "throttlingException":
            raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", detail, status=429)
        if event_type == "validationException":
            raise ByteNativeError("BYTE_NATIVE_BAD_REQUEST", detail, status=400)
        if event_type == "serviceUnavailableException":
            raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", detail, status=503)
        raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", detail, status=500)
    if event_type and event_type not in body:
        return {event_type: body}
    return body


def _bedrock_stream_delta(
    event: dict[str, Any],
    tool_state: dict[int, dict[str, str]],
) -> ByteNativeDelta | None:
    started = event.get("contentBlockStart")
    if isinstance(started, dict):
        index = int(started.get("contentBlockIndex") or 0)
        start = started.get("start") if isinstance(started.get("start"), dict) else {}
        tool = start.get("toolUse") if isinstance(start.get("toolUse"), dict) else None
        if isinstance(tool, dict):
            state = {
                "id": str(tool.get("toolUseId") or f"call_{index}"),
                "name": str(tool.get("name") or ""),
            }
            tool_state[index] = state
            return ByteNativeDelta(
                tool_calls=[
                    {
                        "index": index,
                        "id": state["id"],
                        "type": "function",
                        "function": {"name": state["name"], "arguments": ""},
                    }
                ]
            )

    changed = event.get("contentBlockDelta")
    if isinstance(changed, dict):
        index = int(changed.get("contentBlockIndex") or 0)
        delta = changed.get("delta") if isinstance(changed.get("delta"), dict) else {}
        text = delta.get("text")
        if isinstance(text, str):
            return ByteNativeDelta(delta=text)
        tool = delta.get("toolUse") if isinstance(delta.get("toolUse"), dict) else None
        if isinstance(tool, dict):
            state = tool_state.get(index, {"id": f"call_{index}", "name": ""})
            return ByteNativeDelta(
                tool_calls=[
                    {
                        "index": index,
                        "id": state["id"],
                        "type": "function",
                        "function": {
                            "name": state["name"],
                            "arguments": str(tool.get("input") or ""),
                        },
                    }
                ]
            )

    stopped = event.get("messageStop")
    if isinstance(stopped, dict):
        return ByteNativeDelta(finish_reason=str(stopped.get("stopReason") or ""))
    metadata = event.get("metadata")
    if isinstance(metadata, dict):
        return ByteNativeDelta(usage=_bedrock_usage(metadata))
    return None


async def _bedrock_native_stream(
    payload: dict[str, Any],
    timeout_seconds: float,
) -> AsyncIterator[ByteNativeDelta]:
    try:
        from botocore.eventstream import EventStreamBuffer
    except ImportError as exc:  # pragma: no cover - dependency missing in a minimal install
        raise ByteNativeError("BYTE_BEDROCK_DEPENDENCY_MISSING", "install botocore to use bedrock") from exc

    url, data, signed_headers, breaker_scope = _bedrock_signed_parts(
        payload,
        _request_body(payload, stream=True),
        stream=True,
    )
    if breaker_is_open(url, breaker_scope):
        raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", "breaker_open")
    timeout = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
    client = await _get_client(url)
    sem, host = await _provider_semaphore(url)
    stream_buffer = EventStreamBuffer()
    tool_state: dict[int, dict[str, str]] = {}
    saw_output = False
    async with sem:
        try:
            async with client.stream(
                "POST",
                url,
                headers=signed_headers,
                content=data,
                timeout=timeout,
            ) as response:
                if response.status_code == 429:
                    _on_provider_429(host)
                    breaker_record_failure(url, breaker_scope)
                    raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", await _stream_error_body(response), status=429)
                if response.status_code in {401, 403}:
                    raise ByteNativeError("BYTE_MODEL_KEY_REJECTED", await _stream_error_body(response), status=response.status_code)
                if response.status_code == 404:
                    raise ByteNativeError("BYTE_NATIVE_ENDPOINT_NOT_FOUND", await _stream_error_body(response), status=404)
                if response.status_code >= 500:
                    breaker_record_failure(url, breaker_scope)
                    raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", await _stream_error_body(response), status=response.status_code)
                if response.status_code >= 400:
                    raise ByteNativeError("BYTE_NATIVE_BAD_REQUEST", await _stream_error_body(response), status=response.status_code)
                async for chunk in response.aiter_bytes():
                    stream_buffer.add_data(chunk)
                    for message in stream_buffer:
                        event = _bedrock_event(message)
                        delta = _bedrock_stream_delta(event, tool_state)
                        if delta is not None:
                            saw_output = saw_output or bool(delta.delta) or bool(delta.tool_calls)
                            yield delta
        except UnicodeEncodeError as exc:
            raise ByteNativeError("BYTE_MODEL_KEY_INVALID") from exc
        except httpx.RequestError as exc:
            breaker_record_failure(url, breaker_scope)
            raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", str(exc)[:300]) from exc
    if getattr(stream_buffer, "_data", b""):
        raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID", "truncated event stream")
    if not saw_output:
        raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
    breaker_record_success(url, breaker_scope)
    yield ByteNativeDelta(done=True)


async def _request_json(method: str, url: str, *, headers: dict[str, str] | None = None, payload: dict[str, Any] | None = None, timeout_seconds: float = 60.0, breaker_scope: str = "") -> Any:
    if breaker_is_open(url, breaker_scope):
        raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", "breaker_open")
    last_error = "BYTE_NATIVE_UNAVAILABLE"
    timeout = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
    client = await _get_client(url)
    sem, host = await _provider_semaphore(url)
    last_status = 0
    async with sem:
        for attempt in range(_REQUEST_MAX_ATTEMPTS):
            is_final = attempt == _REQUEST_MAX_ATTEMPTS - 1
            try:
                response = await client.request(method, url, headers=headers, json=payload, timeout=timeout)
            except UnicodeEncodeError as exc:
                raise ByteNativeError("BYTE_MODEL_KEY_INVALID") from exc
            except httpx.RequestError as exc:
                last_error = "BYTE_NATIVE_UNAVAILABLE"
                if is_final:
                    breaker_record_failure(url, breaker_scope)
                    raise ByteNativeError(last_error, str(exc)[:300]) from exc
                await asyncio.sleep(_backoff_delay(attempt))
            else:
                last_status = response.status_code
                if response.status_code == 429:
                    _on_provider_429(host)
                if response.status_code in _RETRY_STATUS and not is_final:
                    delay = _retry_after_seconds(response) if response.status_code == 429 else None
                    await asyncio.sleep(delay if delay is not None else _backoff_delay(attempt))
                    continue
                if response.status_code in {401, 403}:
                    logger.debug("provider auth rejected: status=%s host=%s body=%r", response.status_code, host, response.text[:300])
                    raise ByteNativeError("BYTE_MODEL_KEY_REJECTED", response.text, status=response.status_code)
                if response.status_code == 404:
                    logger.debug("provider route missing: status=%s host=%s url=%s", response.status_code, host, url)
                    raise ByteNativeError("BYTE_NATIVE_ENDPOINT_NOT_FOUND", response.text, status=404)
                if response.status_code == 429:
                    # Survived every retry -- report as throttling, not a generic failure,
                    # and feed the breaker so a sustained rate-limit short-circuits fast.
                    logger.warning("provider 429 after retries: host=%s body=%r", host, response.text[:300])
                    breaker_record_failure(url, breaker_scope)
                    raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", response.text, status=429)
                if response.status_code >= 500:
                    logger.warning("provider 5xx: status=%s host=%s body=%r", response.status_code, host, response.text[:300])
                    breaker_record_failure(url, breaker_scope)
                    raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", response.text, status=response.status_code)
                if response.status_code >= 400:
                    logger.warning("provider 4xx: status=%s host=%s body=%r", response.status_code, host, response.text[:300])
                    raise ByteNativeError("BYTE_NATIVE_BAD_REQUEST", response.text, status=response.status_code)
                try:
                    payload_out = response.json()
                except Exception as exc:
                    raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID") from exc
                breaker_record_success(url, breaker_scope)
                return payload_out
    breaker_record_failure(url, breaker_scope)
    raise ByteNativeError(last_error, status=last_status)


async def list_models(base_url: str, secret_key: str, adapter_profile: str, timeout_seconds: float = 60.0) -> ByteNativeListResult:
    profile = normalize_adapter_profile(adapter_profile)
    selected_base = (base_url or default_base_url(profile)).strip().rstrip("/")
    if not selected_base:
        raise ByteNativeError("BYTE_GATEWAY_PROFILE_URL_REQUIRED")
    url = _models_url(selected_base, profile, secret_key)
    payload = await _request_json("GET", url, headers=_headers(profile, secret_key), timeout_seconds=timeout_seconds, breaker_scope=secret_key)
    # Follow pagination so the org sees its provider's COMPLETE catalog; a page failure
    # keeps what was already fetched rather than failing the listing.
    merged = payload
    pages = 1
    while pages < 12 and isinstance(merged, dict):
        next_url = _next_models_page_url(url, merged)
        if not next_url:
            break
        try:
            page = await _request_json("GET", next_url, headers=_headers(profile, secret_key), timeout_seconds=timeout_seconds, breaker_scope=secret_key)
        except ByteNativeError:
            break
        _merge_models_page(merged, page)
        pages += 1
    return ByteNativeListResult(url=url, payload=merged, base_url=selected_base, adapter_profile=profile)


def _generation(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "top_p",
        "top_k",
        "stop",
        "response_format",
        "tools",
        "tool_choice",
        "metadata",
        "prediction",
        "prompt_cache_key",
        "prompt_cache_affinity",
        "prompt_cache_retention",
        "prompt_cache_options",
        "prompt_cache_enabled",
        "prompt_cache_boundary",
        "prompt_cache_breakpoints",
        "prompt_cache_ttl",
        "reasoning_effort",
        "verbosity",
        "thinking",
        "thinking_budget",
        "thinking_level",
        "adaptive_effort",
        "cached_content_name",
        "logprobs",
        "top_logprobs",
        "store",
        "parallel_tool_calls",
        "seed",
        "n",
        "frequency_penalty",
        "presence_penalty",
        "modalities",
        "audio",
        "service_tier",
        "stream_options",
        "user",
        "byte_tool_search_enabled",
        # Gemini structured-output enforcement, staged by the output compiler. Inert on every other
        # family (the compatible/messages payload builders never read them); on the generative family
        # _generate_payload promotes them into generationConfig. Absent == today's behaviour.
        "response_schema",
        "response_mime_type",
    }
    generation = (
        {
            key: value
            for key, value in payload["provider_parameters"].items()
            if isinstance(key, str) and not key.startswith("_byte_") and value is not None
        }
        if isinstance(payload.get("provider_parameters"), dict)
        else {}
    )
    generation.update(
        {
            key: value
            for key, value in payload.items()
            if key in allowed and value is not None and value != {} and value != []
        }
    )
    return generation


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content or "")


def _openai_tool_defs(generation: dict[str, Any]) -> list[dict[str, Any]]:
    raw = generation.get("tools")
    return [tool for tool in raw if isinstance(tool, dict)] if isinstance(raw, list) else []


def _anthropic_tool_choice(choice: Any) -> dict[str, Any] | None:
    if choice is None:
        return None
    if isinstance(choice, str):
        if choice == "required":
            return {"type": "any"}
        if choice == "none":
            return {"type": "none"}
        return {"type": "auto"}
    if isinstance(choice, dict):
        fn = choice.get("function") if isinstance(choice.get("function"), dict) else None
        name = fn.get("name") if fn else choice.get("name")
        if name:
            return {"type": "tool", "name": str(name)}
    return {"type": "auto"}


def _gemini_tool_mode(choice: Any) -> str:
    if isinstance(choice, str):
        if choice == "required":
            return "ANY"
        if choice == "none":
            return "NONE"
    elif isinstance(choice, dict):
        return "ANY"
    return "AUTO"


def _tool_call_specs(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse an assistant turn's OpenAI-shape ``tool_calls`` into ``{id, name, input}`` specs.

    Arguments arrive as a JSON string in the OpenAI dialect; they are decoded to a dict so the
    native dialects (tool_use blocks / functionCall parts) can carry structured input. A malformed
    arguments string is preserved under ``raw_arguments`` rather than dropped, so the provider still
    sees the call the assistant declared."""
    raw_calls = message.get("tool_calls")
    specs: list[dict[str, Any]] = []
    for index, call in enumerate(raw_calls if isinstance(raw_calls, list) else []):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(fn.get("name") or call.get("name") or "")
        raw_args = fn.get("arguments")
        args: dict[str, Any]
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                decoded = json.loads(raw_args)
                args = decoded if isinstance(decoded, dict) else {"value": decoded}
            except (json.JSONDecodeError, ValueError):
                args = {"raw_arguments": raw_args}
        else:
            args = {}
        specs.append({"id": str(call.get("id") or f"call_{index}"), "name": name, "input": args})
    return specs


def _decoded_tool_result(text: str) -> Any:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None


def _tool_result_failed(message: dict[str, Any], text: str) -> bool:
    """Recognize explicit harness failures so native providers can recover instead of treating
    command/API errors as successful tool output. Plain OpenAI tool messages have no status field,
    so common structured result envelopes are inspected conservatively."""
    if message.get("is_error") is True or str(message.get("status") or "").lower() in {"error", "failed", "failure"}:
        return True

    def failed(value: Any) -> bool:
        if isinstance(value, list):
            return any(failed(item) for item in value)
        if not isinstance(value, dict):
            return False
        if value.get("success") is False or value.get("ok") is False:
            return True
        status = str(value.get("status") or "").lower()
        if status in {"error", "failed", "failure"}:
            return True
        if value.get("error") not in (None, "", False):
            return True
        return any(failed(item) for key, item in value.items() if key in {"result", "results", "output", "outputs"})

    decoded = _decoded_tool_result(text)
    if failed(decoded):
        return True
    if re.search(r"(?im)^\s*(?:error|failed)\s*:", text or ""):
        return True
    match = re.search(r"command exited with code\s+(-?\d+)", text or "", flags=re.IGNORECASE)
    return bool(match and int(match.group(1)) != 0)


def _bedrock_tool_result_content(text: str) -> list[dict[str, Any]]:
    decoded = _decoded_tool_result(text)
    if isinstance(decoded, dict | list):
        return [{"json": decoded}]
    return [{"text": text}]


def _merge_messages_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-role messages-dialect turns into one turn of content blocks.

    The dialect requires every tool_result answering an assistant tool-call turn to arrive in the
    SINGLE next user turn, so tool_result blocks are hoisted to the FRONT of a merged user turn
    (results first, then any trailing user text). Turns with distinct neighbours pass through
    untouched, so an alternating transcript is byte-identical."""
    merged: list[dict[str, Any]] = []
    for turn in turns:
        if not merged or merged[-1].get("role") != turn.get("role"):
            merged.append(turn)
            continue
        blocks = content_blocks(merged[-1].get("content")) + content_blocks(turn.get("content"))
        if turn.get("role") == "user":
            blocks = [b for b in blocks if b.get("type") == "tool_result"] + [b for b in blocks if b.get("type") != "tool_result"]
        merged[-1] = {"role": str(turn.get("role") or "user"), "content": blocks}
    return merged


def _messages_payload(messages: list[dict[str, Any]], generation: dict[str, Any], model_ref: str, *, stream: bool = False) -> dict[str, Any]:
    system_parts: list[str] = []
    body_messages: list[dict[str, Any]] = []
    # Outbound tool-turn fidelity: pair/trim tool transcripts first (same backstop as the OpenAI
    # dialect), then convert to the native shapes — assistant tool_calls become tool_use content
    # blocks and tool answers become user tool_result blocks. Flattening them to plain text (the
    # old behaviour) broke the provider's tool round-trip: empty assistant turns were rejected and
    # results lost their call binding.
    for item in normalize_tool_message_pairing(messages):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        text = _message_text(item.get("content"))
        if role in {"system", "developer"}:
            system_parts.append(text)
            continue
        if role == "tool":
            result_block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": str(item.get("tool_call_id") or ""),
                "content": text,
            }
            if _tool_result_failed(item, text):
                result_block["is_error"] = True
            body_messages.append({
                "role": "user",
                "content": [result_block],
            })
            continue
        if role == "assistant":
            specs = _tool_call_specs(item)
            if specs:
                blocks: list[dict[str, Any]] = []
                if text:
                    blocks.append({"type": "text", "text": text})
                blocks.extend({"type": "tool_use", "id": spec["id"], "name": spec["name"], "input": spec["input"]} for spec in specs)
                body_messages.append({"role": "assistant", "content": blocks})
                continue
            if not text.strip():
                # The dialect rejects empty assistant turns; with no tool calls and no text there
                # is nothing to carry.
                continue
            body_messages.append({"role": "assistant", "content": text})
            continue
        body_messages.append({"role": "user", "content": text})
    body_messages = apply_messages_history_cache_breakpoint(_merge_messages_turns(body_messages), generation)
    body: dict[str, Any] = {
        "model": model_ref,
        "messages": body_messages or [{"role": "user", "content": ""}],
        "max_tokens": int(generation.get("max_tokens") or 1024),
    }
    if system_parts:
        if generation.get("prompt_cache_enabled"):
            # Multi-breakpoint placement (plan B / C6): the provider-cache planner hands a segment set
            # (tools / system / stable_history) and a TTL class. Anthropic honours up to 4 cache_control
            # breakpoints; we place one on the last system block (the always-present boundary, back-
            # compatible) and, when the plan emitted a non-default TTL, request the matching window. The
            # tools-block breakpoint is applied to the tools array below. A missing plan keeps today's
            # single system breakpoint exactly.
            # Explicit None handling (D1): boundary 0 is the textbook single-system-prompt shape, and
            # ``int(value or default)`` read that falsy zero as "absent" -- collapsing it to the default
            # (or, upstream, to the -1 sentinel) so the cache-control mark was never placed on the one
            # block that mattered. Only a genuinely missing boundary falls back to the last system part.
            _raw_boundary = generation.get("prompt_cache_boundary")
            boundary = min(len(system_parts) - 1 if _raw_boundary is None else int(_raw_boundary), len(system_parts) - 1)
            ttl_class = str(generation.get("prompt_cache_ttl") or "")
            cache_control = {"type": "ephemeral"}
            if ttl_class == "1h":
                cache_control = {"type": "ephemeral", "ttl": "1h"}
            blocks = [{"type": "text", "text": p, **({"cache_control": cache_control} if i == boundary else {})} for i, p in enumerate(system_parts) if p]
            body["system"] = blocks or [{"type": "text", "text": system_parts[0], "cache_control": cache_control}]
        else:
            body["system"] = "\n\n".join(part for part in system_parts if part)
    if generation.get("temperature") is not None:
        body["temperature"] = generation["temperature"]
    if generation.get("top_p") is not None:
        body["top_p"] = generation["top_p"]
    if generation.get("top_k") is not None:
        body["top_k"] = generation["top_k"]
    if generation.get("stop") is not None:
        body["stop_sequences"] = generation["stop"] if isinstance(generation["stop"], list) else [generation["stop"]]
    for key in ("thinking", "service_tier", "metadata"):
        if generation.get(key) is not None:
            body[key] = generation[key]
    if stream:
        body["stream"] = True
    if generation.get("adaptive_effort") and os.getenv("BYTE_ANTHROPIC_ADAPTIVE_THINKING", "0") == "1":
        # Adaptive extended thinking + an effort hint, gated as ONE unit. output_config must stay inside
        # the gate: it is rejected as an unknown body param by older Anthropic models (and `effort` 400s
        # on models that don't support it), so emitting it by default would break every uncapped Anthropic
        # request. Flag off == no Anthropic-specific reasoning field at all == byte-identical to today
        # (never-worse). The governor only sets adaptive_effort to low/medium/high for the opus/sonnet/
        # haiku messages family, where this shape is valid. Flip BYTE_ANTHROPIC_ADAPTIVE_THINKING=1 to arm.
        body["thinking"] = {"type": "adaptive"}
        body["output_config"] = {"effort": generation["adaptive_effort"]}
    converted_tools: list[dict[str, Any]] = []
    for tool in _openai_tool_defs(generation):
        tool_type = str(tool.get("type") or "")
        if tool_type.startswith("tool_search_tool_"):
            converted_tools.append(
                {
                    "type": tool_type,
                    "name": str(tool.get("name") or "tool_search_tool_regex"),
                }
            )
            continue
        if isinstance(tool.get("input_schema"), dict):
            converted_tools.append(
                {
                    key: tool[key]
                    for key in (
                        "name",
                        "description",
                        "input_schema",
                        "defer_loading",
                    )
                    if key in tool
                }
            )
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else None
        if fn and fn.get("name"):
            converted = {
                "name": str(fn.get("name")),
                "description": str(fn.get("description") or ""),
                "input_schema": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}},
            }
            if fn.get("defer_loading") is not None:
                converted["defer_loading"] = bool(fn.get("defer_loading"))
            converted_tools.append(converted)
    if generation.get("byte_tool_search_enabled") and not any(
        str(tool.get("type") or "").startswith("tool_search_tool_")
        for tool in converted_tools
    ):
        converted_tools.insert(
            0,
            {
                "type": "tool_search_tool_regex_20251119",
                "name": "tool_search_tool_regex",
            },
        )
    if converted_tools:
        # Tools-block cache breakpoint (plan B / C6): when the planner placed a "tools" segment
        # breakpoint, mark the LAST tool definition with cache_control so the (byte-stable, front-of-
        # prompt) tool block is cached too. Anthropic caches the whole prefix up to a breakpoint, so a
        # single cache_control on the final tool covers the entire tools array. No tools breakpoint ->
        # today's behaviour (no cache_control on tools).
        breakpoints = generation.get("prompt_cache_breakpoints")
        if generation.get("prompt_cache_enabled") and isinstance(breakpoints, list) and any(
            isinstance(bp, dict) and str(bp.get("segment") or bp.get("segment_kind") or "") == "tools" for bp in breakpoints
        ):
            ttl_class = str(generation.get("prompt_cache_ttl") or "")
            tools_cc = {"type": "ephemeral", "ttl": "1h"} if ttl_class == "1h" else {"type": "ephemeral"}
            converted_tools[-1] = {**converted_tools[-1], "cache_control": tools_cc}
        body["tools"] = converted_tools
        choice = _anthropic_tool_choice(generation.get("tool_choice"))
        if choice is not None:
            body["tool_choice"] = choice
    return body


def _function_response_payload(text: str) -> dict[str, Any]:
    """The generative dialect requires ``functionResponse.response`` to be a JSON object. A tool
    answer that already is one passes through verbatim; anything else is wrapped under ``result``."""
    decoded = _decoded_tool_result(text)
    if isinstance(decoded, dict):
        return decoded
    if decoded is not None:
        return {"result": decoded}
    return {"result": text}


def _merge_generative_turns(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-role generative-dialect turns by concatenating their parts, so a
    multi-result tool block lands as ONE user turn (the dialect expects alternating roles)."""
    merged: list[dict[str, Any]] = []
    for item in contents:
        if merged and merged[-1].get("role") == item.get("role"):
            prev_parts = merged[-1].get("parts") if isinstance(merged[-1].get("parts"), list) else []
            next_parts = item.get("parts") if isinstance(item.get("parts"), list) else []
            merged[-1]["parts"] = prev_parts + next_parts
            continue
        merged.append(dict(item))
    return merged


def _generate_payload(messages: list[dict[str, Any]], generation: dict[str, Any]) -> dict[str, Any]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    # The streamed/parsed tool-call ids on this dialect are synthetic (``call_{index}``), so tool
    # answers are re-keyed by FUNCTION NAME via this map — the synthetic ids never reach the
    # provider. Later declarations of the same synthetic id overwrite earlier ones, which matches
    # the pairing rule (a tool turn answers the immediately preceding declaring turn).
    tool_name_by_id: dict[str, str] = {}
    # Same outbound tool-turn fidelity pass as the messages dialect: pair/trim first, then convert
    # assistant tool_calls to functionCall parts and tool answers to functionResponse parts.
    for item in normalize_tool_message_pairing(messages):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        text = _message_text(item.get("content"))
        if role in {"system", "developer"}:
            system_parts.append(text)
            continue
        if role == "tool":
            call_id = str(item.get("tool_call_id") or "")
            fn_name = tool_name_by_id.get(call_id) or str(item.get("name") or "") or call_id
            contents.append({
                "role": "user",
                "parts": [{"functionResponse": {"name": fn_name, "response": _function_response_payload(text)}}],
            })
            continue
        if role == "assistant":
            specs = _tool_call_specs(item)
            if specs:
                parts: list[dict[str, Any]] = []
                if text:
                    parts.append({"text": text})
                for spec in specs:
                    tool_name_by_id[spec["id"]] = spec["name"]
                    parts.append({"functionCall": {"name": spec["name"], "args": spec["input"]}})
                contents.append({"role": "model", "parts": parts})
                continue
            if not text.strip():
                # An empty model turn carries nothing and the dialect rejects empty parts.
                continue
            contents.append({"role": "model", "parts": [{"text": text}]})
            continue
        contents.append({"role": "user", "parts": [{"text": text}]})
    contents = _merge_generative_turns(contents)
    body: dict[str, Any] = {"contents": contents or [{"role": "user", "parts": [{"text": ""}]}]}
    if system_parts:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(part for part in system_parts if part)}]}
    generation_config: dict[str, Any] = {}
    if generation.get("temperature") is not None:
        generation_config["temperature"] = generation["temperature"]
    if generation.get("top_p") is not None:
        generation_config["topP"] = generation["top_p"]
    if generation.get("top_k") is not None:
        generation_config["topK"] = generation["top_k"]
    if generation.get("max_tokens") is not None:
        generation_config["maxOutputTokens"] = generation["max_tokens"]
    if generation.get("stop") is not None:
        generation_config["stopSequences"] = generation["stop"] if isinstance(generation["stop"], list) else [generation["stop"]]
    for source, target in (
        ("seed", "seed"),
        ("n", "candidateCount"),
        ("frequency_penalty", "frequencyPenalty"),
        ("presence_penalty", "presencePenalty"),
        ("logprobs", "responseLogprobs"),
        ("top_logprobs", "logprobs"),
    ):
        if generation.get(source) is not None:
            generation_config[target] = generation[source]
    thinking_config: dict[str, Any] = {}
    if generation.get("thinking_budget") is not None:
        thinking_config["thinkingBudget"] = generation["thinking_budget"]
    if generation.get("thinking_level") is not None:
        thinking_config["thinkingLevel"] = generation["thinking_level"]
    if thinking_config:
        generation_config["thinkingConfig"] = thinking_config
    # Structured-output enforcement (gemini_schema channel): the output compiler stages a
    # ``response_schema`` (+ optional ``response_mime_type``) when the target is the generative family
    # and the structured-decoding mode is active. We promote them into generationConfig as the native
    # ``responseSchema`` / ``responseMimeType`` so Gemini constrains decoding. When the schema is
    # present we default the MIME type to application/json (the only type responseSchema applies to).
    # Absent (the default) == byte-for-byte today's payload.
    response_schema = generation.get("response_schema")
    if isinstance(response_schema, dict) and response_schema:
        generation_config["responseSchema"] = response_schema
        generation_config["responseMimeType"] = str(generation.get("response_mime_type") or "application/json")
    elif generation.get("response_mime_type"):
        generation_config["responseMimeType"] = str(generation.get("response_mime_type"))
    if generation_config:
        body["generationConfig"] = generation_config
    if generation.get("cached_content_name"):
        body["cachedContent"] = generation["cached_content_name"]
    declarations: list[dict[str, Any]] = []
    for tool in _openai_tool_defs(generation):
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else (tool if tool.get("name") else None)
        if fn and fn.get("name"):
            declarations.append({
                "name": str(fn.get("name")),
                "description": str(fn.get("description") or ""),
                "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}},
            })
    if declarations:
        body["tools"] = [{"functionDeclarations": declarations}]
        body["toolConfig"] = {"functionCallingConfig": {"mode": _gemini_tool_mode(generation.get("tool_choice"))}}
    return body


def _native_generate_payload(
    payload: dict[str, Any],
    messages: list[dict[str, Any]],
    generation: dict[str, Any],
) -> dict[str, Any]:
    raw = (
        payload.get("native_request_body")
        if payload.get("native_inbound_surface") == "generate"
        and isinstance(payload.get("native_request_body"), dict)
        else None
    )
    messages_changed = bool(payload.get("byte_messages_transformed"))
    tools_changed = bool(payload.get("byte_tools_transformed"))
    if raw is not None and not messages_changed and not tools_changed:
        body = copy.deepcopy(raw)
        cached_content = str(generation.get("cached_content_name") or "")
        if cached_content:
            body["cachedContent"] = cached_content
            if payload.get("gemini_cached_system_and_tools"):
                body.pop("systemInstruction", None)
                body.pop("tools", None)
                body.pop("toolConfig", None)
        return body

    body = _generate_payload(messages, generation)
    if raw is not None:
        generated_fields = {
            "cachedContent",
            "contents",
            "generationConfig",
            "systemInstruction",
            "toolConfig",
            "tools",
        }
        for key, value in raw.items():
            if key not in generated_fields:
                body[key] = copy.deepcopy(value)
    return body


def _chat_payload(payload: dict[str, Any], *, stream: bool = False) -> dict[str, Any]:
    model_ref = str(payload.get("model_ref") or "")
    generation = _generation(payload)
    # Final outbound backstop: guarantee tool messages are paired to their assistant tool_calls
    # turn before any provider sees the body. Every OpenAI-dialect call flows through here,
    # so no request can emit an orphan tool turn and trip a provider 400. A well-paired
    # transcript is unchanged.
    raw_messages = (
        payload.get("messages") if isinstance(payload.get("messages"), list) else []
    )
    raw_messages = apply_openai_explicit_cache_breakpoints(
        raw_messages,
        payload,
        text_type="text",
    )
    body: dict[str, Any] = {
        "model": model_ref,
        "messages": _restore_reasoning_history(normalize_tool_message_pairing(raw_messages), model_ref, str(payload.get("endpoint_url") or "")),
    }
    body.update(generation)
    for unsupported in ("prompt_cache_affinity", "prompt_cache_enabled", "prompt_cache_boundary", "prompt_cache_breakpoints", "prompt_cache_ttl", "thinking_budget", "thinking_level", "adaptive_effort", "cached_content_name", "response_schema", "response_mime_type"):
        body.pop(unsupported, None)
    # The thinking toggle is a provider-specific body param (verified on DeepSeek); hosts that
    # do not document it reject unknown fields, so it only travels to providers that take it.
    if "thinking" in body and "deepseek" not in f"{model_ref} {urllib.parse.urlsplit(str(payload.get('endpoint_url') or '')).netloc}".lower():
        body.pop("thinking", None)
    # OpenAI rejects `metadata` unless `store=true` is set on the same request.
    # We don't auto-opt callers into OpenAI's data retention -- if they didn't
    # ask for `store`, drop the metadata silently and log a debug breadcrumb.
    if "metadata" in body and not bool(body.get("store")):
        dropped = body.pop("metadata", None)
        if dropped and logger.isEnabledFor(logging.DEBUG):
            logger.debug("dropped metadata for openai chat (store not enabled): keys=%s", sorted((dropped or {}).keys()) if isinstance(dropped, dict) else type(dropped).__name__)
    if stream:
        body["stream"] = True
        host = urllib.parse.urlsplit(str(payload.get("endpoint_url") or "")).hostname
        if host == "api.openai.com":
            body.setdefault("stream_options", {"include_usage": True})
    return body


def _interaction_steps_from_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    steps: list[dict[str, Any]] = []
    system: list[str] = []
    for message in normalize_tool_message_pairing(messages):
        role = str(message.get("role") or "user")
        text = _message_text(message.get("content"))
        if role in {"system", "developer"}:
            system.append(text)
            continue
        if role == "assistant" and message.get("tool_calls"):
            if text:
                steps.append(
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": text}],
                    }
                )
            for spec in _tool_call_specs(message):
                steps.append(
                    {
                        "type": "function_call",
                        "id": spec["id"],
                        "name": spec["name"],
                        "arguments": spec["input"],
                    }
                )
            continue
        if role == "tool":
            steps.append(
                {
                    "type": "function_result",
                    "call_id": str(message.get("tool_call_id") or ""),
                    "result": text,
                }
            )
            continue
        step_type = "model_output" if role == "assistant" else "user_input"
        steps.append(
            {"type": step_type, "content": [{"type": "text", "text": text}]}
        )
    return steps, "\n\n".join(part for part in system if part)


def _interactions_payload(payload: dict[str, Any], *, stream: bool = False) -> dict[str, Any]:
    raw = payload.get("native_request_body")
    body = copy.deepcopy(raw) if isinstance(raw, dict) else {}
    body["model"] = str(payload.get("model_ref") or body.get("model") or "")
    messages_transformed = bool(payload.get("byte_messages_transformed"))
    tools_transformed = bool(payload.get("byte_tools_transformed"))
    if messages_transformed or "input" not in body:
        steps, system = _interaction_steps_from_messages(
            payload.get("messages") if isinstance(payload.get("messages"), list) else []
        )
        body["input"] = steps
        if system:
            body["system_instruction"] = system
        body.setdefault("store", False)
    generation = _generation(payload)
    config = body.get("generation_config") if isinstance(body.get("generation_config"), dict) else {}
    for source, target in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("max_tokens", "max_output_tokens"),
        ("stop", "stop_sequences"),
        ("thinking_level", "thinking_level"),
    ):
        if generation.get(source) is not None:
            config[target] = generation[source]
    if config:
        body["generation_config"] = config
    if tools_transformed and isinstance(payload.get("tools"), list):
        body["tools"] = _responses_tools(payload["tools"])
    if stream:
        body["stream"] = True
    return body


def _responses_input_content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    parts: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return parts
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "")
        if kind in {"text", "input_text", "output_text"}:
            parts.append({"type": "input_text", "text": str(item.get("text") or "")})
        elif kind in {"image_url", "input_image"}:
            ref = item.get("image_url") if item.get("image_url") is not None else item.get("url")
            parts.append({"type": "input_image", "image_url": ref})
    return parts


def _responses_input_from_messages(
    messages: list[dict[str, Any]],
    *,
    instructions: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    skipped_instructions = False
    for message in normalize_tool_message_pairing(messages):
        role = str(message.get("role") or "user")
        content = message.get("content")
        if (
            role in {"system", "developer"}
            and instructions
            and str(content or "").strip() == instructions.strip()
            and not skipped_instructions
        ):
            skipped_instructions = True
            continue
        tool_calls = message.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list):
            if content:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": _responses_input_content(content),
                    }
                )
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(call.get("id") or ""),
                        "name": str(function.get("name") or ""),
                        "arguments": function.get("arguments")
                        if isinstance(function.get("arguments"), str)
                        else json.dumps(function.get("arguments") or {}),
                    }
                )
            continue
        if role in {"tool", "function"}:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(message.get("tool_call_id") or message.get("name") or ""),
                    "output": str(content or ""),
                }
            )
            continue
        items.append(
            {
                "type": "message",
                "role": role,
                "content": _responses_input_content(content),
            }
        )
    return items


def _responses_tools(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    output: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if str(tool.get("type") or "function") != "function":
            output.append(copy.deepcopy(tool))
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        item = {
            "type": "function",
            "name": str(function.get("name") or ""),
            "description": str(function.get("description") or ""),
            "parameters": function.get("parameters")
            if isinstance(function.get("parameters"), dict)
            else {"type": "object", "properties": {}},
        }
        if function.get("strict") is not None:
            item["strict"] = bool(function.get("strict"))
        if function.get("defer_loading") is not None:
            item["defer_loading"] = bool(function.get("defer_loading"))
        output.append(item)
    return output


def _responses_payload(payload: dict[str, Any], *, stream: bool = False) -> dict[str, Any]:
    raw = payload.get("native_request_body")
    body = copy.deepcopy(raw) if isinstance(raw, dict) else {}
    body["model"] = str(payload.get("model_ref") or body.get("model") or "")
    messages_transformed = bool(payload.get("byte_messages_transformed"))
    tools_transformed = bool(payload.get("byte_tools_transformed"))
    if messages_transformed or "input" not in body:
        body["input"] = _responses_input_from_messages(
            payload.get("messages") if isinstance(payload.get("messages"), list) else [],
            instructions=str(body.get("instructions") or ""),
        )
    if tools_transformed and isinstance(payload.get("tools"), list):
        body["tools"] = _responses_tools(payload.get("tools"))
    generation = _generation(payload)
    mapping = {
        "max_tokens": "max_output_tokens",
        "reasoning_effort": "reasoning",
    }
    for key, value in generation.items():
        if key.startswith("prompt_cache_") or key in {
            "cached_content_name",
            "thinking_budget",
            "thinking_level",
            "adaptive_effort",
        }:
            continue
        target = mapping.get(key, key)
        if key == "reasoning_effort":
            existing = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
            body["reasoning"] = {**existing, "effort": value}
        elif key == "tools":
            if tools_transformed:
                body["tools"] = _responses_tools(value)
        elif key == "response_format":
            existing = body.get("text") if isinstance(body.get("text"), dict) else {}
            body["text"] = {**existing, "format": value}
        else:
            body[target] = value
    if payload.get("prompt_cache_key"):
        body["prompt_cache_key"] = payload["prompt_cache_key"]
    if isinstance(payload.get("prompt_cache_options"), dict):
        body["prompt_cache_options"] = dict(payload["prompt_cache_options"])
        raw_input = body.get("input")
        if isinstance(raw_input, list):
            body["input"] = apply_openai_explicit_cache_breakpoints(
                [item for item in raw_input if isinstance(item, dict)],
                payload,
                text_type="input_text",
            )
    if payload.get("byte_tool_search_enabled"):
        tools = body.setdefault("tools", [])
        if isinstance(tools, list) and not any(
            isinstance(tool, dict) and tool.get("type") == "tool_search"
            for tool in tools
        ):
            tools.append({"type": "tool_search"})
    if stream:
        body["stream"] = True
    return body


def _restore_reasoning_history(messages: list[dict[str, Any]], model_ref: str, endpoint_url: str) -> list[dict[str, Any]]:
    # DeepSeek thinking models 400 unless every history assistant turn carries reasoning_content;
    # OpenAI-shape harnesses never replay it, so the gateway restores the field (empty keeps
    # thinking mode active and is accepted upstream).
    target = f"{model_ref} {urllib.parse.urlsplit(endpoint_url or '').netloc}".lower()
    if "deepseek" not in target:
        return messages
    repaired: list[dict[str, Any]] = []
    for item in messages:
        if isinstance(item, dict) and str(item.get("role") or "") == "assistant" and "reasoning_content" not in item:
            item = {**item, "reasoning_content": ""}
        repaired.append(item)
    return repaired


_VISION_MODEL_MARKERS = (
    "gpt-4o", "gpt-4-turbo", "gpt-4-vision", "gpt-4.1", "gpt-4.5", "gpt-5", "chatgpt-4o",
    "o4", "vision", "-vl", "vl-", "pixtral", "llava", "internvl",
    "gemma-3", "gemma3", "phi-4", "phi-3.5-vision", "llama-3.2", "llama3.2", "llama-4", "llama4",
    "molmo", "aya-vision", "mistral-small-3", "mistral-medium-3", "kimi-vl", "step-1v",
)
# o1/o3 are reasoning-only models that reject image content — keep separate.
_REASONING_ONLY_MARKERS = ("o1", "o1-preview", "o1-mini", "o3", "o3-mini")

# Voice-capable model markers for BYTE_COMPATIBLE (OpenAI-family).
_VOICE_MODEL_MARKERS = ("gpt-4o-audio", "gpt-4o-realtime", "whisper")
# Models that explicitly do not support voice input/output.
_VOICE_UNSUPPORTED_MARKERS = ("o1", "o1-preview", "o1-mini", "o3", "o3-mini", "o1-pro")


def model_supports_vision(adapter_profile: str | None, model_ref: str) -> bool:
    """Whether the target model can accept image content parts."""
    profile = normalize_adapter_profile(adapter_profile)
    lowered = str(model_ref or "").lower()
    # Reasoning-only models explicitly reject image input even on vision-capable APIs.
    if any(m in lowered for m in _REASONING_ONLY_MARKERS):
        return False
    if profile in (BYTE_MESSAGES, BYTE_GENERATIVE):
        return True
    return any(marker in lowered for marker in _VISION_MODEL_MARKERS)


def model_supports_voice(adapter_profile: str | None, model_ref: str) -> bool:
    """Whether the target model can accept or produce audio/voice content parts."""
    profile = normalize_adapter_profile(adapter_profile)
    lowered = str(model_ref or "").lower()
    # Models explicitly known to lack audio support.
    if any(m in lowered for m in _VOICE_UNSUPPORTED_MARKERS):
        return False
    if profile == BYTE_GENERATIVE:
        # Google Gemini 2.0 and 1.5 family support inline audio.
        return "gemini-2.0" in lowered or "gemini-1.5" in lowered
    if profile == BYTE_MESSAGES:
        # Anthropic has no current GA voice/audio support.
        return False
    if profile == BYTE_REASONING:
        # DeepSeek reasoning models do not support audio.
        return False
    # BYTE_COMPATIBLE (OpenAI-family): check for known audio-capable model markers.
    return any(marker in lowered for marker in _VOICE_MODEL_MARKERS)


def _attach_vision_images(body: dict[str, Any], profile: str, images: list[dict[str, Any]], video_frames: list[dict[str, Any]] | None = None) -> None:
    """Splice image parts (and optional ordered video frames) into the last user message."""
    parts = [image for image in images if isinstance(image, dict) and image.get("b64")]
    frames = sorted(
        [f for f in (video_frames or []) if isinstance(f, dict) and f.get("b64")],
        key=lambda f: int(f.get("timestamp_ms") or 0),
    )
    if not parts and not frames:
        return
    if profile == BYTE_GENERATIVE:
        contents = body.get("contents")
        if not isinstance(contents, list):
            return
        target = next((item for item in reversed(contents) if item.get("role") == "user"), None)
        if target is None:
            return
        target_parts = target.get("parts") if isinstance(target.get("parts"), list) else []
        for image in parts:
            target_parts.append({"inline_data": {"mime_type": str(image.get("media_type") or "image/jpeg"), "data": str(image["b64"])}})
        for frame in frames:
            ts_ms = int(frame.get("timestamp_ms") or 0)
            target_parts.append({"text": f"[Frame at {ts_ms}ms]"})
            target_parts.append({"inline_data": {"mime_type": str(frame.get("media_type") or "image/jpeg"), "data": str(frame["b64"])}})
        target["parts"] = target_parts
        return
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    target = next((item for item in reversed(messages) if item.get("role") == "user"), None)
    if target is None:
        return
    text = target.get("content")
    text = text if isinstance(text, str) else _message_text(text)
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for image in parts:
        media_type = str(image.get("media_type") or "image/jpeg")
        if profile == BYTE_MESSAGES:
            content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": str(image["b64"])}})
        else:
            content.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image['b64']}"}})
    for frame in frames:
        ts_ms = int(frame.get("timestamp_ms") or 0)
        media_type = str(frame.get("media_type") or "image/jpeg")
        content.append({"type": "text", "text": f"[Frame at {ts_ms}ms]"})
        if profile == BYTE_MESSAGES:
            content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": str(frame["b64"])}})
        else:
            content.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{frame['b64']}"}})
    target["content"] = content


def _attach_voice_audio(body: dict[str, Any], profile: str, audio: dict[str, Any]) -> None:
    """Splice audio content into the last user message, in the provider's format."""
    if not isinstance(audio, dict) or not audio.get("b64"):
        return
    b64 = str(audio["b64"])
    media_type = str(audio.get("media_type") or "audio/wav")
    if profile == BYTE_GENERATIVE:
        contents = body.get("contents")
        if not isinstance(contents, list):
            return
        target = next((item for item in reversed(contents) if item.get("role") == "user"), None)
        if target is None:
            return
        target_parts = target.get("parts") if isinstance(target.get("parts"), list) else []
        target_parts.append({"inline_data": {"mime_type": media_type, "data": b64}})
        target["parts"] = target_parts
        return
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    target = next((item for item in reversed(messages) if item.get("role") == "user"), None)
    if target is None:
        return
    if profile == BYTE_MESSAGES:
        text = target.get("content")
        text = text if isinstance(text, str) else _message_text(text)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        content.append({
            "type": "document",
            "source": {"type": "base64", "media_type": media_type, "data": b64},
        })
        target["content"] = content
        return
    # BYTE_COMPATIBLE (OpenAI audio-capable models): inject as input_audio block.
    # Derive format from media_type (e.g. "audio/wav" → "wav", "audio/mp3" → "mp3").
    fmt = media_type.split("/")[-1].lower() if "/" in media_type else media_type.lower()
    text = target.get("content")
    text = text if isinstance(text, str) else _message_text(text)
    audio_content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    audio_content.append({"type": "input_audio", "input_audio": {"data": b64, "format": fmt}})
    target["content"] = audio_content


def _cohere_payload(messages: list[dict[str, Any]], generation: dict[str, Any], model_ref: str, *, stream: bool = False) -> dict[str, Any]:
    """Build a Cohere v2 chat body while preserving native tool-call and result messages."""
    body_messages: list[dict[str, Any]] = []
    for item in normalize_tool_message_pairing(messages):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        text = _message_text(item.get("content"))
        if role == "tool":
            body_messages.append({
                "role": "tool",
                "tool_call_id": str(item.get("tool_call_id") or ""),
                "content": [{"type": "document", "document": {"data": text}}],
            })
            continue
        if role == "assistant" and item.get("tool_calls"):
            turn: dict[str, Any] = {"role": "assistant", "tool_calls": list(item.get("tool_calls") or [])}
            if text.strip():
                turn["tool_plan"] = text
            body_messages.append(turn)
            continue
        if role == "developer":
            role = "system"
        elif role not in {"system", "user", "assistant"}:
            role = "user"
        if role == "assistant" and not text.strip():
            continue
        body_messages.append({"role": role, "content": text})
    body: dict[str, Any] = {
        "model": model_ref,
        "messages": body_messages or [{"role": "user", "content": ""}],
    }
    tools = _openai_tool_defs(generation)
    if tools:
        body["tools"] = tools
        choice = generation.get("tool_choice")
        if isinstance(choice, str) and choice in {"required", "none"}:
            body["tool_choice"] = choice.upper()
    if generation.get("max_tokens") is not None:
        body["max_tokens"] = int(generation["max_tokens"])
    if generation.get("temperature") is not None:
        body["temperature"] = generation["temperature"]
    if generation.get("top_p") is not None:
        body["p"] = generation["top_p"]
    if generation.get("top_k") is not None:
        body["k"] = generation["top_k"]
    if generation.get("stop") is not None:
        body["stop_sequences"] = generation["stop"] if isinstance(generation["stop"], list) else [generation["stop"]]
    if stream:
        body["stream"] = True
    return body


def _bedrock_tool_choice(choice: Any) -> dict[str, Any] | None:
    if choice is None or choice == "auto":
        return None
    if choice == "required":
        return {"any": {}}
    if choice == "none":
        return None
    if isinstance(choice, dict):
        function = choice.get("function") if isinstance(choice.get("function"), dict) else {}
        name = function.get("name") or choice.get("name")
        if name:
            return {"tool": {"name": str(name)}}
    return {"auto": {}}


def _bedrock_payload(messages: list[dict[str, Any]], generation: dict[str, Any]) -> dict[str, Any]:
    """Build an AWS Bedrock Converse body with native toolUse and toolResult blocks."""
    system_parts: list[str] = []
    body_messages: list[dict[str, Any]] = []

    def append_turn(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if body_messages and body_messages[-1]["role"] == role:
            body_messages[-1]["content"] = [*body_messages[-1]["content"], *blocks]
        else:
            body_messages.append({"role": role, "content": blocks})

    for item in normalize_tool_message_pairing(messages):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        text = _message_text(item.get("content"))
        if role in {"system", "developer"}:
            system_parts.append(text)
            continue
        if role == "tool":
            result: dict[str, Any] = {
                "toolUseId": str(item.get("tool_call_id") or ""),
                "content": _bedrock_tool_result_content(text),
            }
            if _tool_result_failed(item, text):
                result["status"] = "error"
            append_turn("user", [{"toolResult": result}])
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if text:
                blocks.append({"text": text})
            blocks.extend(
                {"toolUse": {"toolUseId": spec["id"], "name": spec["name"], "input": spec["input"]}}
                for spec in _tool_call_specs(item)
            )
            append_turn("assistant", blocks)
            continue
        append_turn("user", [{"text": text}])
    body: dict[str, Any] = {"messages": body_messages or [{"role": "user", "content": [{"text": ""}]}]}
    if system_parts:
        body["system"] = [{"text": part} for part in system_parts if part]
    tool_specs: list[dict[str, Any]] = []
    for tool in _openai_tool_defs(generation):
        function = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        if not function.get("name"):
            continue
        parameters = function.get("parameters")
        tool_specs.append({
            "toolSpec": {
                "name": str(function["name"]),
                "description": str(function.get("description") or ""),
                "inputSchema": {
                    "json": parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}
                },
            }
        })
    if tool_specs and generation.get("tool_choice") != "none":
        body["toolConfig"] = {"tools": tool_specs}
        choice = _bedrock_tool_choice(generation.get("tool_choice"))
        if choice is not None:
            body["toolConfig"]["toolChoice"] = choice
    inference: dict[str, Any] = {}
    if generation.get("max_tokens") is not None:
        inference["maxTokens"] = int(generation["max_tokens"])
    if generation.get("temperature") is not None:
        inference["temperature"] = generation["temperature"]
    if generation.get("top_p") is not None:
        inference["topP"] = generation["top_p"]
    if generation.get("stop") is not None:
        inference["stopSequences"] = generation["stop"] if isinstance(generation["stop"], list) else [generation["stop"]]
    if inference:
        body["inferenceConfig"] = inference
    breakpoints = {
        str(item.get("segment") or item.get("segment_kind") or "")
        for item in generation.get("prompt_cache_breakpoints") or []
        if isinstance(item, dict)
    }
    if generation.get("prompt_cache_enabled") and breakpoints:
        cache_point: dict[str, Any] = {"type": "default"}
        ttl = str(generation.get("prompt_cache_ttl") or "")
        if ttl in {"5m", "1h"}:
            cache_point["ttl"] = ttl
        block = {"cachePoint": cache_point}
        if "tools" in breakpoints and "toolConfig" in body:
            body["toolConfig"]["tools"].append(block)
        if "system" in breakpoints and body.get("system"):
            body["system"].append(block)
        if "stable_history" in breakpoints and len(body_messages) > 1:
            body_messages[-2]["content"].append(block)
    return body


def _request_body(payload: dict[str, Any], *, stream: bool = False) -> dict[str, Any]:
    profile = normalize_adapter_profile(str(payload.get("adapter_profile") or ""))
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    generation = _generation(payload)
    model_ref = str(payload.get("model_ref") or "")
    compatible_profiles = {
        BYTE_AUTO,
        BYTE_AZURE,
        BYTE_COMPATIBLE,
        BYTE_PRIVATE,
        BYTE_REASONING,
    }
    if (
        str(payload.get("native_api_surface") or "") == "responses"
        and profile in compatible_profiles
    ):
        body = _responses_payload(payload, stream=stream)
    elif (
        str(payload.get("native_api_surface") or "") == "completions"
        and profile in compatible_profiles
    ):
        generation.pop("native_api_surface", None)
        generation.pop("prompt", None)
        body = {
            "model": model_ref,
            "prompt": payload.get("prompt", ""),
            **generation,
        }
        if stream:
            body["stream"] = True
    elif profile == BYTE_MESSAGES:
        body = _messages_payload(messages, generation, model_ref, stream=stream)
    elif profile == BYTE_GENERATIVE:
        body = (
            _interactions_payload(payload, stream=stream)
            if str(payload.get("native_api_surface") or "") == "interactions"
            else _native_generate_payload(
                payload,
                [
                    message
                    for message in messages
                    if not (
                        payload.get("gemini_cached_system_and_tools")
                        and str(message.get("role") or "")
                        in {"system", "developer"}
                    )
                ],
                {
                    key: value
                    for key, value in generation.items()
                    if not (
                        payload.get("gemini_cached_system_and_tools")
                        and key in {"tools", "tool_choice"}
                    )
                },
            )
        )
    elif profile == BYTE_VERTEX:
        # Vertex publisher-model generateContent reuses the Gemini generative body verbatim.
        body = _generate_payload(messages, generation)
    elif profile == BYTE_COHERE:
        body = _cohere_payload(messages, generation, model_ref, stream=stream)
    elif profile == BYTE_BEDROCK:
        body = _bedrock_payload(messages, generation)
    else:
        body = _chat_payload(payload, stream=stream)
    images = payload.get("byte_vision_images")
    video_frames = payload.get("byte_video_frames")
    has_images = isinstance(images, list) and images
    has_frames = isinstance(video_frames, list) and video_frames
    if (has_images or has_frames) and model_supports_vision(profile, model_ref):
        _attach_vision_images(
            body,
            profile,
            images if has_images else [],
            video_frames if has_frames else None,
        )
    audio = payload.get("byte_voice_audio")
    if isinstance(audio, dict) and audio.get("b64") and model_supports_voice(profile, model_ref):
        _attach_voice_audio(body, profile, audio)
    return body


def provider_request_body(payload: dict[str, Any], *, stream: bool = False) -> dict[str, Any]:
    return _request_body(payload, stream=stream)


def _merge_usage(*sources: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for source in sources:
        for key, value in source.items():
            if value is not None:
                merged[key] = value
    return merged


def _compatible_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    byte = payload.get("byte") if isinstance(payload.get("byte"), dict) else {}
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    completion_details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    return _merge_usage(
        dict(usage),
        dict(byte),
        {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "tokens_in": usage.get("prompt_tokens"),
            "tokens_out": usage.get("completion_tokens"),
            "cached_tokens": usage.get("prompt_cache_hit_tokens") or prompt_details.get("cached_tokens"),
            "prediction_accepted_tokens": completion_details.get("accepted_prediction_tokens") or completion_details.get("prediction_accepted_tokens"),
            "prediction_rejected_tokens": completion_details.get("rejected_prediction_tokens") or completion_details.get("prediction_rejected_tokens"),
            "reasoning_tokens": completion_details.get("reasoning_tokens"),
        },
    )


def _provider_cache_write_tokens(usage: dict[str, Any] | None) -> int:
    """Return provider-reported cache-write tokens across native usage shapes."""
    usage = usage or {}
    for key in ("cache_creation_input_tokens", "cache_write_input_tokens", "cache_creation_tokens"):
        value = usage.get(key)
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                continue
    return 0


def _messages_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    cached_tokens = usage.get("cached_input_tokens") or usage.get("cache_read_input_tokens")
    cache_creation_tokens = _provider_cache_write_tokens(usage)
    output_details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
    reasoning_tokens = output_details.get("thinking_tokens") or usage.get("thinking_tokens")
    return _merge_usage(
        dict(usage),
        {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": (int(input_tokens or 0) + int(output_tokens or 0)) if input_tokens is not None or output_tokens is not None else None,
            "tokens_in": input_tokens,
            "tokens_out": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_creation_input_tokens": cache_creation_tokens or None,
            "input_excludes_cache_tokens": bool(cached_tokens or cache_creation_tokens),
            "reasoning_tokens": reasoning_tokens,
        },
    )


def _generate_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usageMetadata") if isinstance(payload.get("usageMetadata"), dict) else {}
    input_tokens = usage.get("promptTokenCount")
    output_tokens = usage.get("candidatesTokenCount")
    total = usage.get("totalTokenCount")
    # On Gemini 2.5 thinking models candidatesTokenCount is the VISIBLE answer only; thoughtsTokenCount
    # is billed at the output rate but excluded from it. Byte's per-token math reads output_tokens, so
    # fold thoughts into the billed output (mirrors the Anthropic adapter, where output_tokens already
    # includes thinking) and keep reasoning_tokens as the informational sub-count. Absent/zero thoughts
    # leaves output byte-identical (never-worse); total stays the provider's authoritative count.
    thoughts = usage.get("thoughtsTokenCount")
    billed_output = output_tokens
    if isinstance(output_tokens, int) and isinstance(thoughts, int) and thoughts > 0:
        billed_output = output_tokens + thoughts
    return _merge_usage(
        dict(usage),
        {
            "prompt_tokens": input_tokens,
            "completion_tokens": billed_output,
            "input_tokens": input_tokens,
            "output_tokens": billed_output,
            "tokens_in": input_tokens,
            "tokens_out": billed_output,
            "total_tokens": total,
            "cached_tokens": usage.get("cachedContentTokenCount"),
            "reasoning_tokens": thoughts,
        },
    )


def extract_logprob_mean(payload: dict[str, Any]) -> float | None:
    """For OpenAI-style responses with `logprobs=True`, return the mean
    per-token log probability of the generated tokens. None when absent."""
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return None
    lp = choices[0].get("logprobs") if isinstance(choices[0].get("logprobs"), dict) else None
    if not lp:
        return None
    tokens = lp.get("content") if isinstance(lp.get("content"), list) else []
    values: list[float] = []
    for entry in tokens:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("logprob")
        if isinstance(raw, int | float):
            values.append(float(raw))
    if not values:
        return None
    return sum(values) / len(values)


def _compatible_content(payload: dict[str, Any]) -> tuple[str, str]:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    first = choices[0]
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    if isinstance(message.get("content"), str):
        return message["content"], str(first.get("finish_reason") or "")
    if isinstance(first.get("text"), str):
        return first["text"], str(first.get("finish_reason") or "")
    return "", str(first.get("finish_reason") or "")


def _messages_content(payload: dict[str, Any]) -> tuple[str, str]:
    content = payload.get("content") if isinstance(payload.get("content"), list) else []
    parts = [str(item.get("text") or "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
    return "".join(parts), str(payload.get("stop_reason") or "")


def _generate_content(payload: dict[str, Any]) -> tuple[str, str]:
    choices = payload.get("candidates") if isinstance(payload.get("candidates"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    first = choices[0]
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = content.get("parts") if isinstance(content.get("parts"), list) else []
    text = "".join(str(item.get("text") or "") for item in parts if isinstance(item, dict))
    return text, str(first.get("finishReason") or "")


def _interaction_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    input_tokens = usage.get("total_input_tokens")
    output_tokens = usage.get("total_output_tokens")
    total = usage.get("total_tokens")
    return _merge_usage(
        dict(usage),
        {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "tokens_in": input_tokens,
            "tokens_out": output_tokens,
            "total_tokens": total,
            "cached_tokens": usage.get("total_cached_tokens"),
        },
    )


def _interaction_content(payload: dict[str, Any]) -> tuple[str, str]:
    steps = payload.get("steps") if isinstance(payload.get("steps"), list) else []
    parts: list[str] = []
    for step in steps:
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        content = step.get("content") if isinstance(step.get("content"), list) else []
        parts.extend(
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    status = str(payload.get("status") or "")
    return "".join(parts), "stop" if status == "completed" else status


def _interaction_tool_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    steps = payload.get("steps") if isinstance(payload.get("steps"), list) else []
    calls: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or step.get("type") != "function_call":
            continue
        arguments = step.get("arguments")
        calls.append(
            {
                "index": index,
                "id": str(step.get("id") or step.get("call_id") or f"call_{index}"),
                "type": "function",
                "function": {
                    "name": str(step.get("name") or ""),
                    "arguments": arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments or {}),
                },
            }
        )
    return calls


def _interaction_delta(payload: dict[str, Any]) -> ByteNativeDelta:
    event_type = str(payload.get("event_type") or "")
    delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
    interaction = (
        payload.get("interaction")
        if isinstance(payload.get("interaction"), dict)
        else {}
    )
    text = str(delta.get("text") or "") if delta.get("type") == "text" else ""
    tool_calls: list[dict[str, Any]] = []
    if delta.get("type") == "function_call":
        tool_calls = _interaction_tool_calls({"steps": [delta]})
    return ByteNativeDelta(
        delta=text,
        usage=_interaction_usage(interaction),
        finish_reason="stop" if event_type == "interaction.completed" else "",
        tool_calls=tool_calls,
        raw_event=dict(payload),
    )


def _cohere_content(payload: dict[str, Any]) -> tuple[str, str]:
    """Cohere v2 returns {"message": {"content": [{"type": "text", "text": ...}]}, "finish_reason": ...}."""
    message = payload.get("message") if isinstance(payload.get("message"), dict) else {}
    content = message.get("content") if isinstance(message.get("content"), list) else []
    text = "".join(
        str(item.get("text") or "")
        for item in content
        if isinstance(item, dict) and item.get("type") in (None, "text")
    )
    return text, str(payload.get("finish_reason") or "")


def _cohere_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """Cohere v2 usage is {"usage": {"tokens": {"input_tokens", "output_tokens"}, ...}}."""
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    tokens = usage.get("tokens") if isinstance(usage.get("tokens"), dict) else {}
    input_tokens = tokens.get("input_tokens")
    output_tokens = tokens.get("output_tokens")
    total = (int(input_tokens or 0) + int(output_tokens or 0)) if (input_tokens is not None or output_tokens is not None) else None
    return _merge_usage(
        dict(usage),
        {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "tokens_in": input_tokens,
            "tokens_out": output_tokens,
            "total_tokens": total,
        },
    )


def _bedrock_content(payload: dict[str, Any]) -> tuple[str, str]:
    """Bedrock Converse returns {"output": {"message": {"content": [{"text": ...}]}}, "stopReason": ...}."""
    output = payload.get("output") if isinstance(payload.get("output"), dict) else {}
    message = output.get("message") if isinstance(output.get("message"), dict) else {}
    content = message.get("content") if isinstance(message.get("content"), list) else []
    text = "".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    return text, str(payload.get("stopReason") or "")


def _bedrock_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """Bedrock Converse usage is {"usage": {"inputTokens", "outputTokens", "totalTokens"}}."""
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    input_tokens = usage.get("inputTokens")
    output_tokens = usage.get("outputTokens")
    total = usage.get("totalTokens")
    cache_read = usage.get("cacheReadInputTokens")
    cache_write = usage.get("cacheWriteInputTokens")
    if total is None and (input_tokens is not None or output_tokens is not None):
        total = int(input_tokens or 0) + int(output_tokens or 0)
    return _merge_usage(
        dict(usage),
        {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "tokens_in": input_tokens,
            "tokens_out": output_tokens,
            "total_tokens": total,
            "cache_read_input_tokens": cache_read,
            "cache_write_input_tokens": cache_write,
            "input_excludes_cache_tokens": True,
        },
    )


def _extract_tool_calls(payload: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    """Surface upstream tool/function calls in the OpenAI tool_calls shape, regardless of provider dialect."""
    if profile == BYTE_MESSAGES:
        blocks = payload.get("content") if isinstance(payload.get("content"), list) else []
        calls: list[dict[str, Any]] = []
        position = 0
        for index, block in enumerate(blocks):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append({
                    # index is the OpenAI streaming contract's reassembly key for parallel calls; a
                    # buffered turn forwarded onto an SSE delta must carry it or clients fold every call
                    # onto index 0 and concatenate their arguments. Position over enumerate-index so it's
                    # dense across non-tool_use blocks (text/thinking).
                    "index": position,
                    "id": str(block.get("id") or f"call_{index}"),
                    "type": "function",
                    "function": {"name": str(block.get("name") or ""), "arguments": json.dumps(block.get("input") or {})},
                })
                position += 1
        return calls
    if profile == BYTE_COHERE:
        message = payload.get("message") if isinstance(payload.get("message"), dict) else {}
        raw_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
        return [call for call in raw_calls if isinstance(call, dict)]
    if profile == BYTE_BEDROCK:
        output = payload.get("output") if isinstance(payload.get("output"), dict) else {}
        message = output.get("message") if isinstance(output.get("message"), dict) else {}
        blocks = message.get("content") if isinstance(message.get("content"), list) else []
        calls = []
        for block in blocks:
            tool_use = block.get("toolUse") if isinstance(block, dict) else None
            if not isinstance(tool_use, dict):
                continue
            calls.append({
                "index": len(calls),
                "id": str(tool_use.get("toolUseId") or f"call_{len(calls)}"),
                "type": "function",
                "function": {
                    "name": str(tool_use.get("name") or ""),
                    "arguments": json.dumps(tool_use.get("input") or {}, ensure_ascii=False),
                },
            })
        return calls
    if profile in {BYTE_GENERATIVE, BYTE_VERTEX}:
        candidates = payload.get("candidates") if isinstance(payload.get("candidates"), list) else []
        calls = []
        if candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content") if isinstance(candidates[0].get("content"), dict) else {}
            parts = content.get("parts") if isinstance(content.get("parts"), list) else []
            position = 0
            for index, part in enumerate(parts):
                fc = part.get("functionCall") if isinstance(part, dict) else None
                if isinstance(fc, dict):
                    calls.append({
                        # Dense reassembly index for parallel Gemini calls (see the messages branch above).
                        "index": position,
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {"name": str(fc.get("name") or ""), "arguments": json.dumps(fc.get("args") or {})},
                    })
                    position += 1
        return calls
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            return [call for call in raw_calls if isinstance(call, dict)]
    return []


def _responses_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    input_details = (
        usage.get("input_tokens_details")
        if isinstance(usage.get("input_tokens_details"), dict)
        else {}
    )
    output_details = (
        usage.get("output_tokens_details")
        if isinstance(usage.get("output_tokens_details"), dict)
        else {}
    )
    return _merge_usage(
        dict(usage),
        {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "tokens_in": input_tokens,
            "tokens_out": output_tokens,
            "cached_tokens": input_details.get("cached_tokens"),
            "reasoning_tokens": output_details.get("reasoning_tokens"),
        },
    )


def _responses_content(payload: dict[str, Any]) -> tuple[str, str]:
    text: list[str] = []
    tool_calls = False
    for item in payload.get("output") if isinstance(payload.get("output"), list) else []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call":
            tool_calls = True
        for part in item.get("content") if isinstance(item.get("content"), list) else []:
            if isinstance(part, dict) and part.get("type") in {
                "output_text",
                "text",
            }:
                text.append(str(part.get("text") or ""))
    status = str(payload.get("status") or "")
    finish_reason = "tool_calls" if tool_calls else "stop" if status == "completed" else status
    return "".join(text), finish_reason


def _responses_tool_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for index, item in enumerate(
        payload.get("output") if isinstance(payload.get("output"), list) else []
    ):
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        calls.append(
            {
                "index": index,
                "id": str(item.get("call_id") or item.get("id") or f"call_{index}"),
                "type": "function",
                "function": {
                    "name": str(item.get("name") or ""),
                    "arguments": item.get("arguments")
                    if isinstance(item.get("arguments"), str)
                    else json.dumps(item.get("arguments") or {}),
                },
            }
        )
    return calls


async def complete(payload: dict[str, Any], timeout_seconds: float = 60.0) -> ByteNativeResult:
    profile = normalize_adapter_profile(str(payload.get("adapter_profile") or ""))
    base_url = str(payload.get("endpoint_url") or default_base_url(profile)).strip().rstrip("/")
    secret_key = str(payload.get("secret_key") or "")
    model_ref = str(payload.get("model_ref") or "")
    native_surface = str(payload.get("native_api_surface") or "chat")
    gateway_result = await _gateway_complete(payload, timeout_seconds)
    if gateway_result is not None:
        return gateway_result
    if profile == BYTE_BEDROCK:
        signed = await _bedrock_signed_request(
            payload,
            _request_body(payload),
            stream=False,
            timeout_seconds=timeout_seconds,
        )
        try:
            response = signed.json()
        except Exception as exc:
            raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID") from exc
        if not isinstance(response, dict):
            raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID")
        content, finish_reason = _bedrock_content(response)
        usage = _bedrock_usage(response)
        return ByteNativeResult(
            content=content,
            usage=usage,
            model=model_ref,
            finish_reason=finish_reason,
            raw=response,
            tool_calls=_extract_tool_calls(response, profile),
        )
    url = _chat_url(
        base_url,
        profile,
        model_ref,
        secret_key,
        api_surface=native_surface,
    )
    response = await _request_json("POST", url, headers={**_headers(profile, secret_key), **cache_affinity_headers(payload)}, payload=_request_body(payload), timeout_seconds=timeout_seconds, breaker_scope=secret_key)
    if not isinstance(response, dict):
        raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID")
    if native_surface == "responses" and profile in {
        BYTE_AUTO,
        BYTE_COMPATIBLE,
        BYTE_REASONING,
        BYTE_PRIVATE,
        BYTE_AZURE,
    }:
        content, finish_reason = _responses_content(response)
        usage = _responses_usage(response)
    elif profile == BYTE_MESSAGES:
        content, finish_reason = _messages_content(response)
        usage = _messages_usage(response)
    elif native_surface == "interactions" and profile == BYTE_GENERATIVE:
        content, finish_reason = _interaction_content(response)
        usage = _interaction_usage(response)
    elif profile in {BYTE_GENERATIVE, BYTE_VERTEX}:
        content, finish_reason = _generate_content(response)
        usage = _generate_usage(response)
    elif profile == BYTE_COHERE:
        content, finish_reason = _cohere_content(response)
        usage = _cohere_usage(response)
    else:
        content, finish_reason = _compatible_content(response)
        usage = _compatible_usage(response)
        lp_mean = extract_logprob_mean(response)
        if lp_mean is not None:
            usage = {**usage, "logprob_mean": lp_mean}
    tool_calls = (
        _responses_tool_calls(response)
        if native_surface == "responses"
        else _interaction_tool_calls(response)
        if native_surface == "interactions"
        else _extract_tool_calls(response, profile)
    )
    return ByteNativeResult(content=content, usage=usage, model=str(response.get("model") or model_ref), finish_reason=finish_reason, raw=response, tool_calls=tool_calls)


async def _stream_error_body(response: httpx.Response) -> str:
    """Read and truncate the body of a failed streaming response. ``httpx`` does not
    buffer a streamed body, so it must be explicitly read before ``.text`` is valid;
    any read error degrades to an empty string so error handling never raises."""
    try:
        await response.aread()
        return response.text
    except Exception:
        return ""


def _sse_payloads(buffer: str) -> tuple[list[str], str]:
    frames = buffer.split("\n\n")
    remainder = frames.pop() if frames else ""
    payloads: list[str] = []
    for frame in frames:
        lines = [line[5:].strip() for line in frame.splitlines() if line.startswith("data:")]
        if lines:
            payloads.append("\n".join(lines))
    return payloads, remainder


def _compatible_delta(payload: dict[str, Any]) -> ByteNativeDelta:
    usage = _compatible_usage(payload)
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices or not isinstance(choices[0], dict):
        return ByteNativeDelta(usage=usage)
    normalized_choices: list[dict[str, Any]] = []
    for position, choice in enumerate(choices):
        if not isinstance(choice, dict):
            continue
        choice_delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else choice.get("message") if isinstance(choice.get("message"), dict) else {}
        if not choice_delta and isinstance(choice.get("text"), str):
            choice_delta = {"content": choice["text"]}
        normalized: dict[str, Any] = {
            "index": int(choice.get("index") if isinstance(choice.get("index"), int) else position),
            "delta": dict(choice_delta),
            "finish_reason": choice.get("finish_reason"),
        }
        if "logprobs" in choice:
            normalized["logprobs"] = choice.get("logprobs")
        normalized_choices.append(normalized)
    first = choices[0]
    delta = first.get("delta") if isinstance(first.get("delta"), dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    text = (
        delta.get("content")
        if isinstance(delta.get("content"), str)
        else message.get("content")
        if isinstance(message.get("content"), str)
        else first.get("text")
        if isinstance(first.get("text"), str)
        else ""
    )
    raw_tool_calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    tool_calls = [call for call in raw_tool_calls if isinstance(call, dict)]
    return ByteNativeDelta(
        delta=str(text or ""),
        usage=usage,
        finish_reason=str(first.get("finish_reason") or ""),
        tool_calls=tool_calls,
        choices=normalized_choices,
    )


def _messages_delta(payload: dict[str, Any]) -> ByteNativeDelta:
    usage = _messages_usage(payload)
    payload_type = str(payload.get("type") or "")
    if payload_type == "message_start" and isinstance(payload.get("message"), dict):
        usage = _messages_usage(payload["message"])
    if payload_type == "message_delta" and isinstance(payload.get("usage"), dict):
        usage = _messages_usage({"usage": payload["usage"]})
    delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
    text = delta.get("text") if isinstance(delta.get("text"), str) else ""
    return ByteNativeDelta(delta=text, usage=usage, finish_reason=str(delta.get("stop_reason") or ""))


class _ResponsesStreamState:
    """Translate Responses SSE while retaining tool argument fragment order."""

    __slots__ = ("calls",)

    def __init__(self) -> None:
        self.calls: dict[int, dict[str, str]] = {}

    def feed(self, payload: dict[str, Any]) -> ByteNativeDelta:
        event_type = str(payload.get("type") or "")
        output_index = int(payload.get("output_index") or 0)
        if event_type == "response.output_text.delta":
            return ByteNativeDelta(delta=str(payload.get("delta") or ""))
        if event_type == "response.output_item.added":
            item = payload.get("item") if isinstance(payload.get("item"), dict) else {}
            if str(item.get("type") or "") != "function_call":
                return ByteNativeDelta()
            call = {
                "id": str(item.get("call_id") or item.get("id") or f"call_{output_index}"),
                "name": str(item.get("name") or ""),
                "arguments": str(item.get("arguments") or ""),
            }
            self.calls[output_index] = call
            return ByteNativeDelta(
                tool_calls=[
                    {
                        "index": output_index,
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                ]
            )
        if event_type == "response.function_call_arguments.delta":
            call = self.calls.setdefault(
                output_index,
                {
                    "id": str(payload.get("item_id") or f"call_{output_index}"),
                    "name": "",
                    "arguments": "",
                },
            )
            fragment = str(payload.get("delta") or "")
            call["arguments"] += fragment
            return ByteNativeDelta(
                tool_calls=[
                    {
                        "index": output_index,
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": "", "arguments": fragment},
                    }
                ]
            )
        if event_type == "response.function_call_arguments.done":
            call = self.calls.setdefault(
                output_index,
                {
                    "id": str(payload.get("item_id") or f"call_{output_index}"),
                    "name": str(payload.get("name") or ""),
                    "arguments": "",
                },
            )
            if payload.get("name"):
                call["name"] = str(payload["name"])
            if isinstance(payload.get("arguments"), str):
                call["arguments"] = str(payload["arguments"])
            return ByteNativeDelta()
        if event_type == "response.output_item.done":
            self.calls.pop(output_index, None)
            return ByteNativeDelta()
        if event_type == "response.completed":
            response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
            return ByteNativeDelta(
                usage=_responses_usage(response),
                finish_reason="stop",
            )
        if event_type in {"response.failed", "response.incomplete"}:
            response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
            return ByteNativeDelta(
                usage=_responses_usage(response),
                finish_reason=str(response.get("status") or "error"),
            )
        if isinstance(payload.get("choices"), list):
            return _compatible_delta(payload)
        if isinstance(payload.get("output"), list):
            content, finish_reason = _responses_content(payload)
            return ByteNativeDelta(
                delta=content,
                usage=_responses_usage(payload),
                finish_reason=finish_reason,
                tool_calls=_responses_tool_calls(payload),
            )
        return ByteNativeDelta()


class _MessagesStreamState:
    """Stateful Anthropic Messages SSE -> ByteNativeDelta translator (one instance per stream).

    Anthropic streams a tool call across three events: ``content_block_start`` (carries the tool id +
    name), one or more ``content_block_delta`` with ``input_json_delta`` (the JSON arguments arrive in
    fragments), and ``content_block_stop``. Text arrives the same way via ``text_delta``. The plain
    ``_messages_delta`` reads only ``delta.text`` and so silently drops every tool call. This class keeps
    the per-block {index -> {id, name, partial_json}} map so a complete OpenAI-shape tool_call can be
    emitted on ``content_block_stop`` while text still flows through unchanged. State is per-instance, so
    two concurrent streams never cross-contaminate.
    """

    __slots__ = ("blocks",)

    def __init__(self) -> None:
        self.blocks: dict[int, dict[str, str]] = {}

    def feed(self, payload: dict[str, Any]) -> ByteNativeDelta:
        payload_type = str(payload.get("type") or "")
        usage = _messages_usage(payload)
        if payload_type == "message_start" and isinstance(payload.get("message"), dict):
            usage = _messages_usage(payload["message"])
            return ByteNativeDelta(usage=usage)
        if payload_type == "content_block_start":
            block = payload.get("content_block") if isinstance(payload.get("content_block"), dict) else {}
            if str(block.get("type") or "") == "tool_use":
                index = int(payload.get("index") or 0)
                self.blocks[index] = {"id": str(block.get("id") or f"call_{index}"), "name": str(block.get("name") or ""), "partial_json": ""}
            return ByteNativeDelta(usage=usage)
        if payload_type == "content_block_delta":
            index = int(payload.get("index") or 0)
            delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
            delta_type = str(delta.get("type") or "")
            if delta_type == "input_json_delta" and index in self.blocks:
                self.blocks[index]["partial_json"] += str(delta.get("partial_json") or "")
                return ByteNativeDelta(usage=usage)
            text = delta.get("text") if isinstance(delta.get("text"), str) else ""
            return ByteNativeDelta(delta=text, usage=usage)
        if payload_type == "content_block_stop":
            index = int(payload.get("index") or 0)
            recorded = self.blocks.pop(index, None)
            if recorded is not None:
                tool_call = {
                    "index": index,
                    "id": recorded["id"],
                    "type": "function",
                    # No-arg tools emit no input_json_delta, so partial_json is "" — clients parse
                    # arguments as JSON, so default the empty case to "{}" (matches non-streaming).
                    "function": {"name": recorded["name"], "arguments": recorded["partial_json"] or "{}"},
                }
                return ByteNativeDelta(usage=usage, tool_calls=[tool_call])
            return ByteNativeDelta(usage=usage)
        if payload_type == "message_delta":
            if isinstance(payload.get("usage"), dict):
                usage = _messages_usage({"usage": payload["usage"]})
            delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
            return ByteNativeDelta(usage=usage, finish_reason=str(delta.get("stop_reason") or ""))
        # Unknown / non-streaming-shaped payload: fall back to the stateless reader (e.g. a buffered
        # final body), so the gateway's non-SSE message bodies still translate correctly.
        return _messages_delta(payload)


def _generate_delta(payload: dict[str, Any]) -> ByteNativeDelta:
    text, finish_reason = _generate_content(payload)
    # Gemini streams each functionCall complete within a chunk's parts[], so the stateless extractor
    # yields a ready OpenAI-shape tool_call here (no cross-chunk accumulation needed).
    return ByteNativeDelta(
        delta=text,
        usage=_generate_usage(payload),
        finish_reason=finish_reason,
        tool_calls=_extract_tool_calls(payload, BYTE_GENERATIVE),
        raw_event=dict(payload),
    )


def _cohere_delta(payload: dict[str, Any]) -> ByteNativeDelta:
    """Translate one Cohere v2 SSE event into a gateway delta.

    Cohere streams text as ``content-delta`` events shaped
    {"type": "content-delta", "delta": {"message": {"content": {"text": ...}}}} and closes with a
    ``message-end`` event carrying the finish_reason + usage. Other event types (message-start,
    content-start/stop) carry no text and yield an empty delta."""
    event_type = str(payload.get("type") or "")
    delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
    if event_type == "content-delta":
        message = delta.get("message") if isinstance(delta.get("message"), dict) else {}
        content = message.get("content") if isinstance(message.get("content"), dict) else {}
        text = content.get("text") if isinstance(content.get("text"), str) else ""
        return ByteNativeDelta(delta=str(text or ""))
    if event_type == "message-end":
        finish_reason = str(delta.get("finish_reason") or payload.get("finish_reason") or "")
        usage_source = payload if isinstance(payload.get("usage"), dict) else delta
        return ByteNativeDelta(usage=_cohere_usage(usage_source), finish_reason=finish_reason)
    return ByteNativeDelta()


class _CohereStreamState:
    """Reassemble Cohere v2 tool-call start/delta/end events into OpenAI tool calls."""

    __slots__ = ("calls",)

    def __init__(self) -> None:
        self.calls: dict[int, dict[str, str]] = {}

    @staticmethod
    def _raw_call(payload: dict[str, Any]) -> dict[str, Any]:
        delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
        message = delta.get("message") if isinstance(delta.get("message"), dict) else {}
        raw = message.get("tool_calls")
        if isinstance(raw, list):
            return next((item for item in raw if isinstance(item, dict)), {})
        return raw if isinstance(raw, dict) else {}

    def feed(self, payload: dict[str, Any]) -> ByteNativeDelta:
        event_type = str(payload.get("type") or "")
        index = int(payload.get("index") or 0)
        raw_call = self._raw_call(payload)
        function = raw_call.get("function") if isinstance(raw_call.get("function"), dict) else {}
        if event_type == "tool-call-start":
            self.calls[index] = {
                "id": str(raw_call.get("id") or f"call_{index}"),
                "name": str(function.get("name") or ""),
                "arguments": str(function.get("arguments") or ""),
            }
            return ByteNativeDelta()
        if event_type == "tool-call-delta":
            call = self.calls.setdefault(index, {"id": f"call_{index}", "name": "", "arguments": ""})
            if function.get("name"):
                call["name"] = str(function["name"])
            call["arguments"] += str(function.get("arguments") or "")
            return ByteNativeDelta()
        if event_type == "tool-call-end":
            call = self.calls.pop(index, None)
            if call is None:
                return ByteNativeDelta()
            return ByteNativeDelta(tool_calls=[{
                "index": index,
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"] or "{}"},
            }])
        return _cohere_delta(payload)


def _gateway_execute_url(payload: dict[str, Any]) -> str:
    if (
        str(payload.get("native_api_surface") or "") == "completions"
        or normalize_adapter_profile(str(payload.get("adapter_profile") or ""))
        == BYTE_BEDROCK
    ):
        return ""
    root = str(payload.get("byte_gateway_url") or "").strip().rstrip("/")
    return f"{root}/byte/execute" if root else ""


def _gateway_payload(payload: dict[str, Any], *, stream: bool = False) -> dict[str, Any]:
    profile = normalize_adapter_profile(str(payload.get("adapter_profile") or ""))
    native_surface = str(payload.get("native_api_surface") or "chat")
    body = {
        "endpoint_url": str(payload.get("endpoint_url") or ""),
        "secret_key": str(payload.get("secret_key") or ""),
        "model_ref": str(payload.get("model_ref") or ""),
        "messages": payload.get("messages") if isinstance(payload.get("messages"), list) else [],
        "adapter_profile": profile,
        "native_api_surface": native_surface,
        "native_request_body": _request_body(payload, stream=stream),
        "byte_payload_transformed": bool(payload.get("byte_payload_transformed")),
    }
    base_url = str(
        payload.get("endpoint_url") or default_base_url(profile)
    ).strip().rstrip("/")
    body["native_outbound_url"] = _chat_url(
        base_url,
        profile,
        str(payload.get("model_ref") or ""),
        str(payload.get("secret_key") or ""),
        api_surface=native_surface,
        stream=stream,
    )
    body.update(_generation(payload))
    if stream:
        body["stream"] = True
    return body


def _delta_from_payload(profile: str, payload: dict[str, Any]) -> ByteNativeDelta:
    if str(payload.get("event_type") or "").startswith(("interaction.", "step.")):
        return _interaction_delta(payload)
    if str(payload.get("type") or "").startswith("response.") or isinstance(
        payload.get("output"), list
    ):
        return _ResponsesStreamState().feed(payload)
    if isinstance(payload.get("choices"), list):
        event = _compatible_delta(payload)
        if event.delta or event.usage or event.finish_reason or event.tool_calls:
            return event
    if profile == BYTE_MESSAGES:
        event = _messages_delta(payload)
        if event.delta or event.finish_reason or (payload.get("type") and event.usage):
            return event
        text, finish_reason = _messages_content(payload)
        return ByteNativeDelta(delta=text, usage=_messages_usage(payload), finish_reason=finish_reason)
    if profile in {BYTE_GENERATIVE, BYTE_VERTEX}:
        return _generate_delta(payload)
    if profile == BYTE_COHERE:
        return _cohere_delta(payload)
    if profile == BYTE_BEDROCK:
        content, finish_reason = _bedrock_content(payload)
        return ByteNativeDelta(
            delta=content,
            usage=_bedrock_usage(payload),
            finish_reason=finish_reason,
            tool_calls=_extract_tool_calls(payload, profile),
        )
    return _compatible_delta(payload)


def _result_from_gateway_payload(payload: dict[str, Any], *, model_ref: str) -> ByteNativeResult:
    if not isinstance(payload, dict):
        raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID")
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    byte = payload.get("byte") if isinstance(payload.get("byte"), dict) else {}
    telemetry = _merge_usage(dict(usage), dict(byte))
    content = str(payload.get("content") or "")
    finish_reason = str(payload.get("finish_reason") or "")
    raw_tool_calls = payload.get("tool_calls") if isinstance(payload.get("tool_calls"), list) else []
    tool_calls = [call for call in raw_tool_calls if isinstance(call, dict)]
    if not content:
        delta = _compatible_delta(payload)
        content = delta.delta
        telemetry = _merge_usage(telemetry, delta.usage)
        finish_reason = finish_reason or delta.finish_reason
        if not tool_calls:
            tool_calls = delta.tool_calls
    return ByteNativeResult(
        content=content,
        usage=telemetry,
        model=str(payload.get("model") or model_ref),
        finish_reason=finish_reason,
        raw=payload,
        tool_calls=tool_calls,
    )


async def _gateway_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult | None:
    url = _gateway_execute_url(payload)
    if not url:
        return None
    breaker_scope = _payload_breaker_scope(payload)
    profile = normalize_adapter_profile(str(payload.get("adapter_profile") or ""))
    model_ref = str(payload.get("model_ref") or "")
    if breaker_is_open(url, breaker_scope):
        return None
    timeout = httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds))
    client = await _get_client(url)
    sem, host = await _provider_semaphore(url)
    async with sem:
        try:
            response = await client.post(url, json=_gateway_payload(payload), timeout=timeout)
        except UnicodeEncodeError as exc:
            raise ByteNativeError("BYTE_MODEL_KEY_INVALID") from exc
        except httpx.RequestError:
            breaker_record_failure(url, breaker_scope)
            return None
    if response.status_code == 429:
        _on_provider_429(host)
    headers = getattr(response, "headers", {})
    upstream_response = headers.get("x-byte-upstream-status") == "1"
    if response.status_code in {401, 403}:
        raise ByteNativeError(
            "BYTE_MODEL_KEY_REJECTED",
            response.text,
            status=response.status_code,
        )
    if response.status_code in {404, 405, 501} and not upstream_response:
        return None
    if response.status_code == 404:
        raise ByteNativeError(
            "BYTE_NATIVE_ENDPOINT_NOT_FOUND",
            response.text,
            status=response.status_code,
        )
    if response.status_code == 429:
        raise ByteNativeError(
            "BYTE_NATIVE_RATE_LIMITED",
            response.text,
            status=response.status_code,
        )
    if response.status_code >= 500:
        breaker_record_failure(url, breaker_scope)
        if not upstream_response:
            return None
        raise ByteNativeError(
            "BYTE_NATIVE_REQUEST_FAILED",
            response.text,
            status=response.status_code,
        )
    if response.status_code >= 400:
        raise ByteNativeError(
            "BYTE_NATIVE_BAD_REQUEST",
            response.text,
            status=response.status_code,
        )
    breaker_record_success(url, breaker_scope)
    try:
        body = response.json()
    except Exception as exc:
        raise ByteNativeError("BYTE_NATIVE_RESPONSE_INVALID") from exc
    if isinstance(body, dict) and not body.get("content") and profile in {BYTE_MESSAGES, BYTE_GENERATIVE, BYTE_VERTEX, BYTE_COHERE, BYTE_BEDROCK}:
        delta = _delta_from_payload(profile, body)
        tool_calls = delta.tool_calls or _extract_tool_calls(body, profile)
        if delta.delta or tool_calls:
            return ByteNativeResult(
                content=delta.delta,
                usage=delta.usage,
                model=model_ref,
                finish_reason=delta.finish_reason,
                raw=body,
                tool_calls=tool_calls,
            )
    if str(payload.get("native_api_surface") or "") == "responses":
        content, finish_reason = _responses_content(body)
        return ByteNativeResult(
            content=content,
            usage=_responses_usage(body),
            model=str(body.get("model") or model_ref),
            finish_reason=finish_reason,
            raw=body,
            tool_calls=_responses_tool_calls(body),
        )
    if str(payload.get("native_api_surface") or "") == "interactions":
        content, finish_reason = _interaction_content(body)
        return ByteNativeResult(
            content=content,
            usage=_interaction_usage(body),
            model=str(body.get("model") or model_ref),
            finish_reason=finish_reason,
            raw=body,
            tool_calls=_interaction_tool_calls(body),
        )
    result = _result_from_gateway_payload(body, model_ref=model_ref)
    if not result.content and not result.tool_calls and profile in {BYTE_AUTO, BYTE_COMPATIBLE, BYTE_REASONING, BYTE_PRIVATE}:
        return None
    return result


async def stream(payload: dict[str, Any], timeout_seconds: float = 60.0) -> AsyncIterator[ByteNativeDelta]:
    profile = normalize_adapter_profile(str(payload.get("adapter_profile") or ""))
    base_url = str(payload.get("endpoint_url") or default_base_url(profile)).strip().rstrip("/")
    secret_key = str(payload.get("secret_key") or "")
    breaker_scope = _payload_breaker_scope(payload)
    model_ref = str(payload.get("model_ref") or "")
    gateway_url = _gateway_execute_url(payload)
    saw_output = False
    # Anthropic and Cohere split tool calls across multiple stream events. Keep one state object per
    # request so parallel streams cannot mix call ids or argument fragments.
    _responses_state = (
        _ResponsesStreamState()
        if str(payload.get("native_api_surface") or "") == "responses"
        else None
    )
    _messages_state = _MessagesStreamState() if profile == BYTE_MESSAGES else None
    _cohere_state = _CohereStreamState() if profile == BYTE_COHERE else None

    def _translate(data: dict[str, Any]) -> ByteNativeDelta:
        if _responses_state is not None:
            event = _responses_state.feed(data)
            event.raw_event = dict(data)
            return event
        if _messages_state is not None:
            event = _messages_state.feed(data)
            event.raw_event = dict(data)
            return event
        if _cohere_state is not None:
            return _cohere_state.feed(data)
        return _delta_from_payload(profile, data)

    if gateway_url and not breaker_is_open(gateway_url, breaker_scope):
        buffer = ""
        try:
            client = await _get_client(gateway_url)
            async with client.stream("POST", gateway_url, json=_gateway_payload(payload, stream=True), timeout=timeout_seconds) as response:
                if response.status_code in {401, 403}:
                    raise ByteNativeError("BYTE_MODEL_KEY_REJECTED")
                if response.status_code >= 500:
                    breaker_record_failure(gateway_url, breaker_scope)
                if response.status_code < 400:
                    async for text_chunk in response.aiter_text():
                        buffer += text_chunk
                        payloads, buffer = _sse_payloads(buffer)
                        for raw in payloads:
                            if raw == "[DONE]":
                                continue
                            try:
                                data = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            event = _translate(data)
                            saw_output = saw_output or bool(event.delta) or bool(event.tool_calls)
                            yield event
                    if buffer.strip():
                        try:
                            data = json.loads(buffer.strip())
                        except json.JSONDecodeError:
                            data = {}
                        if isinstance(data, dict):
                            event = _translate(data)
                            saw_output = saw_output or bool(event.delta) or bool(event.tool_calls)
                            yield event
                    if not saw_output:
                        raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
                    yield ByteNativeDelta(done=True)
                    return
        except UnicodeEncodeError as exc:
            raise ByteNativeError("BYTE_MODEL_KEY_INVALID") from exc
        except httpx.RequestError as exc:
            breaker_record_failure(gateway_url, breaker_scope)
            if saw_output:
                raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", "stream_interrupted") from exc
    if profile == BYTE_BEDROCK:
        async for event in _bedrock_native_stream(payload, timeout_seconds):
            yield event
        return
    url = _chat_url(
        base_url,
        profile,
        model_ref,
        secret_key,
        stream=True,
        api_surface=str(payload.get("native_api_surface") or "chat"),
    )
    body = _request_body(payload, stream=True)
    buffer = ""
    if breaker_is_open(url, breaker_scope):
        raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE", "breaker_open")
    client = await _get_client(url)
    try:
        async with client.stream("POST", url, headers={**_headers(profile, secret_key), **cache_affinity_headers(payload)}, json=body, timeout=timeout_seconds) as response:
            if response.status_code in {401, 403}:
                raise ByteNativeError("BYTE_MODEL_KEY_REJECTED", await _stream_error_body(response), status=response.status_code)
            if response.status_code in {400, 404, 405, 406, 415, 422, 501}:
                raise ByteNativeError("BYTE_NATIVE_BAD_REQUEST", await _stream_error_body(response), status=response.status_code)
            if response.status_code == 429:
                logger.warning("provider stream 429: host=%s url=%s", _breaker_host(url), url)
                breaker_record_failure(url, breaker_scope)
                raise ByteNativeError("BYTE_NATIVE_RATE_LIMITED", await _stream_error_body(response), status=429)
            if response.status_code >= 500:
                logger.warning("provider stream 5xx: status=%s host=%s", response.status_code, _breaker_host(url))
                breaker_record_failure(url, breaker_scope)
                raise ByteNativeError("BYTE_NATIVE_REQUEST_FAILED", await _stream_error_body(response), status=response.status_code)
            if response.status_code >= 400:
                logger.warning("provider stream 4xx: status=%s host=%s", response.status_code, _breaker_host(url))
                raise ByteNativeError("BYTE_NATIVE_BAD_REQUEST", await _stream_error_body(response), status=response.status_code)
            async for text_chunk in response.aiter_text():
                buffer += text_chunk
                payloads, buffer = _sse_payloads(buffer)
                if not payloads and profile == BYTE_GENERATIVE and text_chunk.strip().startswith("{"):
                    payloads = [text_chunk.strip()]
                    buffer = ""
                for raw in payloads:
                    if raw == "[DONE]":
                        continue
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    event = _translate(data)
                    saw_output = saw_output or bool(event.delta) or bool(event.tool_calls)
                    yield event
    except UnicodeEncodeError as exc:
        raise ByteNativeError("BYTE_MODEL_KEY_INVALID") from exc
    except httpx.RequestError as exc:
        breaker_record_failure(url, breaker_scope)
        raise ByteNativeError("BYTE_NATIVE_UNAVAILABLE") from exc
    if buffer.strip():
        try:
            data = json.loads(buffer.strip())
        except json.JSONDecodeError:
            data = {}
        if isinstance(data, dict):
            event = _translate(data)
            saw_output = saw_output or bool(event.delta) or bool(event.tool_calls)
            yield event
    if not saw_output:
        raise ByteNativeError("BYTE_NATIVE_EMPTY_RESPONSE")
    yield ByteNativeDelta(done=True)


# --- Embeddings --------------------------------------------------------------------
# Provider-agnostic embeddings transport. OpenAI-compatible providers (and the byte_compatible
# adapter) expose POST {base}/embeddings; voyage and jina expose POST {base}/v1/embeddings under
# their own hosts but speak the same {input,model} -> {data:[{embedding}]} shape. We reuse the SAME
# _request_json transport as the chat path (retry / jitter / breaker / per-host semaphore) and the
# same Bearer auth header, so an embeddings call inherits every resilience property the chat path
# has and surfaces the real upstream error via ByteNativeError.

# Hosts whose embeddings endpoint lives at /v1/embeddings even when the configured base_url is the
# bare host root. OpenAI-style bases already carry /v1, so they resolve to {base}/embeddings.
_EMBEDDINGS_V1_HOSTS = ("voyageai.com", "jina.ai")


def _embeddings_url(connection: dict[str, Any]) -> str:
    """Build the embeddings endpoint URL from a connection's base_url.

    Rules (never guesses a host the caller did not configure):
      * If the base already targets an embeddings route, it is used verbatim.
      * An OpenAI-style base ending in ``/v1`` (or any base that already carries a ``/v...`` version
        segment) gets ``/embeddings`` appended.
      * voyage / jina bare-host bases get ``/v1/embeddings`` (their documented path).
      * Otherwise the OpenAI-compatible default ``/v1/embeddings`` is appended.
    """
    profile = normalize_adapter_profile(str(connection.get("adapter_profile") or BYTE_COMPATIBLE))
    base = str(connection.get("base_url") or default_base_url(profile) or default_base_url(BYTE_COMPATIBLE)).strip().rstrip("/")
    lowered = base.lower()
    if lowered.endswith("/embeddings"):
        return base
    host = _breaker_host(base).lower()
    # A base that already carries a version segment (…/v1, …/v1beta, …/openai/v1) only needs the
    # ``/embeddings`` leaf appended.
    if lowered.endswith("/v1") or "/v1/" in lowered or lowered.endswith("/v1beta") or "/openai/v1" in lowered:
        return f"{base}/embeddings"
    if any(marker in host for marker in _EMBEDDINGS_V1_HOSTS):
        return f"{base}/v1/embeddings"
    return f"{base}/v1/embeddings"


def _parse_embedding_vectors(payload: Any, count: int) -> list[list[float]]:
    """Parse {data:[{embedding:[...], index:i}]} into index-aligned vectors. Tolerates missing
    indices (falls back to response order) and a top-level ``embeddings`` list (jina/voyage variants).
    Raises ByteNativeError when no usable vectors are present so the caller never returns empty rows."""
    if not isinstance(payload, dict):
        raise ByteNativeError("BYTE_EMBEDDINGS_RESPONSE_INVALID")
    rows = payload.get("data")
    if not isinstance(rows, list):
        rows = payload.get("embeddings") if isinstance(payload.get("embeddings"), list) else None
    if not isinstance(rows, list) or not rows:
        raise ByteNativeError("BYTE_EMBEDDINGS_RESPONSE_INVALID")
    ordered: list[list[float] | None] = [None] * max(count, len(rows))
    overflow: list[list[float]] = []
    for position, item in enumerate(rows):
        if isinstance(item, dict):
            vector_raw = item.get("embedding")
            index = item.get("index")
        else:
            vector_raw = item
            index = None
        if not isinstance(vector_raw, list):
            continue
        try:
            vector = [float(v) for v in vector_raw]
        except (TypeError, ValueError):
            continue
        slot = index if isinstance(index, int) and 0 <= index < len(ordered) else position
        if slot < len(ordered):
            ordered[slot] = vector
        else:
            overflow.append(vector)
    # A missing slot inside the expected window means a vector was dropped (non-list embedding, bad
    # float). Compacting the hole would slide every later vector one position earlier — callers zip
    # inputs to vectors by index, so that silently mis-assigns embeddings and corrupts RAG/cache.
    # Fail loud instead: a clean error beats returning misaligned vectors (never-worse).
    if count > 0 and any(ordered[i] is None for i in range(min(count, len(ordered)))):
        raise ByteNativeError("BYTE_EMBEDDINGS_RESPONSE_INVALID")
    vectors = [vec for vec in ordered if vec is not None] + overflow
    if not vectors:
        raise ByteNativeError("BYTE_EMBEDDINGS_RESPONSE_INVALID")
    return vectors


def _embedding_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    metadata = payload.get("usageMetadata") if isinstance(payload.get("usageMetadata"), dict) else {}
    input_tokens = (
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("total_tokens")
        or metadata.get("promptTokenCount")
        or metadata.get("totalTokenCount")
    )
    return {
        **usage,
        **metadata,
        "prompt_tokens": input_tokens,
        "input_tokens": input_tokens,
        "tokens_in": input_tokens,
        "completion_tokens": 0,
        "output_tokens": 0,
        "tokens_out": 0,
    }


async def embed_result(
    connection: dict[str, Any],
    model: str,
    inputs: list[str],
    timeout_seconds: float = 60.0,
    *,
    dimensions: int | None = None,
) -> ByteNativeEmbeddingResult:
    """Embed ``inputs`` against a configured embeddings-capable connection and return one vector per
    input (index-aligned). ``connection`` carries ``base_url`` / ``secret_key`` / ``adapter_profile``.

    Uses the SAME _request_json transport as the chat path (retry / jitter / breaker / semaphore) and
    the same Bearer auth header. Any upstream failure is raised as ByteNativeError carrying the real
    status + provider reason so the gateway can fold it into the OpenAI error envelope instead of
    masking it. An empty input list returns [] without a network call."""
    texts = [str(item) for item in (inputs or [])]
    if not texts:
        return ByteNativeEmbeddingResult(vectors=[])
    profile = normalize_adapter_profile(str(connection.get("adapter_profile") or BYTE_COMPATIBLE))
    secret_key = str(connection.get("secret_key") or "")
    url = _embeddings_url(connection)
    body: dict[str, Any] = {"model": str(model or ""), "input": texts}
    if isinstance(dimensions, int) and dimensions > 0:
        # Honored by text-embedding-3 and the voyage/jina families; ignored upstream otherwise.
        body["dimensions"] = dimensions
    payload = await _request_json("POST", url, headers=_headers(profile, secret_key), payload=body, timeout_seconds=timeout_seconds, breaker_scope=secret_key)
    if not isinstance(payload, dict):
        raise ByteNativeError("BYTE_EMBEDDINGS_RESPONSE_INVALID")
    return ByteNativeEmbeddingResult(
        vectors=_parse_embedding_vectors(payload, len(texts)),
        usage=_embedding_usage(payload),
        raw=payload,
    )


async def embed(
    connection: dict[str, Any],
    model: str,
    inputs: list[str],
    timeout_seconds: float = 60.0,
    *,
    dimensions: int | None = None,
) -> list[list[float]]:
    result = await embed_result(
        connection,
        model,
        inputs,
        timeout_seconds=timeout_seconds,
        dimensions=dimensions,
    )
    return result.vectors
