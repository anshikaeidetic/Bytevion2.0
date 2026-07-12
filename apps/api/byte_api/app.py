from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import byte_attest, byte_bcu, byte_prove, byte_recorder, byte_run_diff, money
from .attachments import AttachmentNotReady, register_attachment_routes
from .auth import CurrentUser, optional_user, require_billing_role, require_user_or_dev
from .byte_billing import billing_enabled
from .byte_utils import billing_period_end
from .config import get_settings
from .crypto import decrypt_text
from .db import get_session, init_db
from .enterprise_routes import register_enterprise_routes
from .exact_optimization import (
    METHOD_REGISTRY,
    MIN_GATE_SAMPLES,
    active_methods_for_cell,
    capture_direct_payload,
    deduplicate_embedding_inputs,
    demote_method_activations,
    embedding_gate_dimensions,
    restore_embedding_order,
    validate_provider_usage,
)
from .exact_routes import register_exact_routes
from .harness_catalog import is_supported_harness
from .media_routes import register_media_routes
from .models import (
    ByteAlias,
    ByteBillingInvoice,
    ByteClientKey,
    ByteCostCenter,
    ByteEndpoint,
    ByteModelConnection,
    BytePlan,
    BytePrincipal,
    ByteRequest,
    ByteRequestMethodEffect,
    ByteSubscription,
    ByteTeam,
    ByteWorkflowRun,
    Organization,
)
from .product import register_product_routes
from .schemas import (
    AliasCreate,
    AliasOut,
    ChatCompleteOut,
    ChatRequest,
    EndpointCreate,
    EndpointOut,
    KeyCreate,
    KeyCreateOut,
    KeyOut,
    KeyRotate,
    RequestOut,
    WorkflowRunOut,
)
from .security import configure_security
from .services import (
    _org_plan_slug,
    _org_provider_mode,
    _record_fields_for_columns,
    _resolve_bcu_rate_card,
    anthropic_to_chat_request,
    assemble_monthly_invoice,
    assign_seat,
    billing_ledger_totals,
    billing_quote_for_alias,
    brand_scan_summary,
    build_workload_plan,
    collect_invoice_via_razorpay,
    create_alias,
    create_client_key,
    create_endpoint,
    enforce_usage_quota,
    ensure_org,
    execute_chat,
    execute_chat_stream,
    execute_chat_stream_events,
    execute_messages_stream,
    execute_workload_plan,
    get_subscription,
    handle_razorpay_webhook,
    idempotency_fingerprint,
    idempotency_lookup,
    idempotency_store,
    kv_cache_health,
    list_workflow_runs,
    metrics_summary,
    record_usage_ledger,
    resolve_alias,
    resolve_client_key,
    revenue_rollup,
    rotate_client_key,
    serialize_dt,
    sidecar_health,
    start_sidecar_if_needed,
    stop_sidecar,
    subscribe_org,
    upsert_plan,
    usage_count,
    verify_workload_plan,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await start_sidecar_if_needed()
    import asyncio as _asyncio

    # Bind the persistent embedding L2 and warm-start the in-process L1 from the hottest rows. Env-gated
    # (BYTE_EMBED_CACHE_PERSIST) and backgrounded so it never delays readiness; with persist off it is a
    # clean no-op and the embedding cache stays the pure in-process LRU.
    from byte_embedding_cache.store import install_store_and_warm

    from .gemini_cache import shutdown_cached_content_tasks, warm_cached_content_handles
    from .provider_cache import (
        shutdown_prefix_survival_tasks,
        warm_prefix_survival_cache,
    )

    app.state.embed_l2_task = _asyncio.create_task(install_store_and_warm())
    app.state.gemini_cache_warm_task = _asyncio.create_task(
        warm_cached_content_handles()
    )
    app.state.prefix_survival_warm_task = _asyncio.create_task(
        warm_prefix_survival_cache()
    )
    yield
    persist_tasks = list(getattr(app.state, "embedding_persist_tasks", set()))
    if persist_tasks:
        await _asyncio.gather(*persist_tasks, return_exceptions=True)
    warm_tasks = [
        task
        for task in (
            getattr(app.state, "embed_l2_task", None),
            getattr(app.state, "gemini_cache_warm_task", None),
            getattr(app.state, "prefix_survival_warm_task", None),
        )
        if task is not None
    ]
    if warm_tasks:
        await _asyncio.gather(*warm_tasks, return_exceptions=True)
    await shutdown_cached_content_tasks()
    await shutdown_prefix_survival_tasks()
    await stop_sidecar()
    from .native_adapters import aclose_clients

    await aclose_clients()


def endpoint_out(item: ByteEndpoint) -> EndpointOut:
    return EndpointOut(
        id=item.id,
        label=item.label,
        adapter_profile=item.adapter_profile,
        status=item.status,
        secret_last4=item.secret_last4,
        created_at=serialize_dt(item.created_at),
    )


def alias_out(item: ByteAlias) -> AliasOut:
    return AliasOut(
        id=item.id,
        endpoint_id=item.endpoint_id,
        alias=item.alias,
        enabled=item.enabled,
        input_price_per_million=item.input_price_per_million,
        output_price_per_million=item.output_price_per_million,
        created_at=serialize_dt(item.created_at),
    )


def key_out(item: ByteClientKey) -> KeyOut:
    return KeyOut(
        id=item.id,
        name=item.name,
        key_prefix=item.key_prefix,
        harness=str(getattr(item, "harness", "") or "legacy"),
        model_alias=str(getattr(item, "model_alias", "") or ""),
        principal_id=str(getattr(item, "principal_id", "") or ""),
        team_id=str(getattr(item, "team_id", "") or ""),
        cost_center_id=str(getattr(item, "cost_center_id", "") or ""),
        key_type=str(getattr(item, "key_type", "person") or "person"),
        active=item.active,
        last_used_at=serialize_dt(item.last_used_at) if item.last_used_at else None,
        expires_at=serialize_dt(item.expires_at) if item.expires_at else None,
        created_at=serialize_dt(item.created_at),
    )


# Byte error code -> HTTP status for the gateway (/v1/*) surface. Anything not listed
# is treated as a provider/upstream failure (502 Bad Gateway). This lets the
# OpenAI/Anthropic-compatible non-streaming endpoints return a correct non-200 instead
# of a 200 carrying a placeholder body, so clients reliably detect
# failure and the right remediation fires.
_BYTE_ERROR_STATUS: dict[str, int] = {
    "BYTE_ALIAS_NOT_CONFIGURED": 503,
    # A pinned model that resolves-but-is-disabled, or is unknown: 404 (OpenAI's
    # model_not_found contract) so a disabled/typo'd route is never silently
    # served+billed as a different model.
    "BYTE_MODEL_DISABLED": 404,
    "BYTE_MODEL_NOT_FOUND": 404,
    # A present-but-wrong key (revoked/expired/typo/wrong scheme): 401 invalid_api_key,
    # distinct from the absent-key BYTE_KEY_REQUIRED.
    "BYTE_INVALID_API_KEY": 401,
    "BYTE_KEY_REQUIRED": 401,
    "BYTE_NOT_FOUND": 404,
    "BYTE_NATIVE_UNAVAILABLE": 503,
    # A genuine internal/unexpected failure (not a provider outage): 500, so a real bug is
    # not masked as a transient 503 the client would retry forever.
    "BYTE_INTERNAL_ERROR": 500,
    "BYTE_NATIVE_RATE_LIMITED": 429,
    "BYTE_USAGE_QUOTA_EXCEEDED": 429,
    # Internal billing-attribution guard (the principal org could not be resolved): a 500 with a
    # generic message, NOT a 400 echoing the internal code as if the client sent a bad request.
    "BYTE_BILLABLE_ORG_UNRESOLVED": 500,
    "BYTE_MODEL_KEY_REJECTED": 401,
    "BYTE_MODEL_KEY_INVALID": 401,
    "BYTE_NATIVE_ENDPOINT_NOT_FOUND": 404,
    "BYTE_NATIVE_BAD_REQUEST": 400,
    "BYTE_NATIVE_EMPTY_RESPONSE": 502,
    "BYTE_NATIVE_RESPONSE_INVALID": 502,
    "BYTE_NATIVE_REQUEST_FAILED": 502,
    "BYTE_EMBEDDINGS_NOT_CONFIGURED": 503,
    "BYTE_EMBEDDINGS_INPUT_REQUIRED": 400,
    "BYTE_EMBEDDINGS_BATCH_TOO_LARGE": 400,
    "BYTE_EMBEDDINGS_PROVIDER_FAILED": 502,
    "BYTE_EMBEDDINGS_RESPONSE_INVALID": 502,
}


def _status_for_byte_error(code: str, upstream_status: int = 0) -> int:
    """Resolve the HTTP status to return for a Byte error code. A meaningful upstream
    status (the provider's own 4xx/5xx) is preferred so the contract mirrors what the
    provider returned; otherwise fall back to the code map, defaulting to 502."""
    if upstream_status and (400 <= upstream_status < 600):
        return upstream_status
    return _BYTE_ERROR_STATUS.get(code, 502)


def _openai_error(code: str, status_code: int, *, message: str = "", upstream_status: int = 0) -> JSONResponse:
    """OpenAI-shaped gateway error. OpenAI-compatible clients parse a union of a normal
    completion and {error:{message,type,code}}; FastAPI's default {detail:...} body fails
    that union, which is what leaves Cline/Cursor/opencode showing an unparseable error.
    ``message`` carries the real upstream reason when available (so users see *why* it
    failed, not just the code); ``code`` stays machine-readable. The legacy ``detail`` key
    is kept alongside for first-party request inspection."""
    error_obj: dict[str, Any] = {"message": message or code, "type": "byte_gateway_error", "code": code}
    if upstream_status:
        error_obj["param"] = f"upstream_status={upstream_status}"
    return JSONResponse(status_code=status_code, content={"error": error_obj, "detail": code})


def _value_error_response(exc: ValueError, *, anthropic: bool = False) -> JSONResponse:
    """Map a request-path ValueError to its HTTP envelope. A code in the status map (e.g. an internal
    billing-attribution guard) takes its mapped status; a 5xx is returned with a generic message so an
    internal code is never echoed to the client as if it were a bad-request reason. Everything else stays
    a 400 (the historical default for a genuine client input error)."""
    code = str(exc) or "BYTE_BAD_REQUEST"
    status_code = _BYTE_ERROR_STATUS.get(code, 400)
    message = "internal error" if status_code >= 500 else code
    if anthropic:
        return _anthropic_error(code, status_code, message=message)
    return _openai_error(code, status_code, message=message)


def _anthropic_error(code: str, status_code: int, *, message: str = "", upstream_status: int = 0) -> JSONResponse:
    """Anthropic Messages-shaped gateway error for the /v1/messages surface, with the
    legacy ``detail`` key retained for first-party callers."""
    error_obj: dict[str, Any] = {"type": "byte_gateway_error", "message": message or code, "code": code}
    if upstream_status:
        error_obj["param"] = f"upstream_status={upstream_status}"
    return JSONResponse(status_code=status_code, content={"type": "error", "error": error_obj, "detail": code})


def _google_error(code: str, status_code: int, *, message: str = "") -> JSONResponse:
    status_name = {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        409: "ABORTED",
        429: "RESOURCE_EXHAUSTED",
        503: "UNAVAILABLE",
    }.get(status_code, "INTERNAL")
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": status_code,
                "message": message or code,
                "status": status_name,
            }
        },
    )


def _chat_error_response(
    metrics: dict[str, Any],
    *,
    anthropic: bool = False,
    google: bool = False,
) -> Response:
    """Build the gateway error envelope for a non-streaming chat result whose
    ``metrics["status"] == "error"``. Maps the Byte/upstream code to an HTTP status and
    surfaces the provider's reason so the failure is both detectable and explainable."""
    code = str(metrics.get("error_code") or "BYTE_NATIVE_REQUEST_FAILED")
    detail = str(metrics.get("error_detail") or "").strip()
    upstream_status = int(metrics.get("error_status") or 0)
    status_code = _status_for_byte_error(code, upstream_status)
    upstream_body = metrics.get("_upstream_error_body")
    if upstream_status and isinstance(upstream_body, str) and upstream_body:
        try:
            json.loads(upstream_body)
            media_type = "application/json"
        except (TypeError, ValueError, json.JSONDecodeError):
            media_type = "text/plain"
        return Response(content=upstream_body, status_code=status_code, media_type=media_type)
    message = f"{code}: {detail}" if detail else code
    if google:
        return _google_error(code, status_code, message=message)
    if anthropic:
        return _anthropic_error(code, status_code, message=message, upstream_status=upstream_status)
    return _openai_error(code, status_code, message=message, upstream_status=upstream_status)


def _lookup_error_response(exc: LookupError, *, anthropic: bool = False) -> JSONResponse:
    """Map a model-resolution LookupError to its HTTP envelope. A pinned model that
    resolves-but-is-disabled (BYTE_MODEL_DISABLED) or is unknown (BYTE_MODEL_NOT_FOUND)
    is a 404 (OpenAI model_not_found); everything else (an empty org) stays the
    503 BYTE_ALIAS_NOT_CONFIGURED contract the seamless callers expect."""
    code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
    if code in {"BYTE_MODEL_DISABLED", "BYTE_MODEL_NOT_FOUND"}:
        message = "the requested model is disabled for this account" if code == "BYTE_MODEL_DISABLED" else "the requested model does not exist"
        if anthropic:
            return _anthropic_error(code, 404, message=message)
        return _openai_error(code, 404, message=message)
    if anthropic:
        return _anthropic_error("BYTE_ALIAS_NOT_CONFIGURED", 503)
    return _openai_error("BYTE_ALIAS_NOT_CONFIGURED", 503)


def _resolved_model_echo(metrics: dict[str, Any], fallback: str) -> str:
    """Echo the RESOLVED alias Byte actually served, not the raw payload.model.

    An OpenAI client trusts the response ``model`` to be the model that ran; echoing
    back the caller's arbitrary string (e.g. a typo, or ``auto``) makes it
    untrustworthy. ``selected_alias`` is the concrete enabled alias chosen."""
    resolved = str(metrics.get("selected_alias") or metrics.get("alias") or "").strip()
    return resolved or fallback


def _created_ts(metrics: dict[str, Any]) -> int:
    """Unix seconds for the response ``created`` field. Uses the request's recorded
    instant when present, else now -- OpenAI/Anthropic clients and SDKs expect it."""
    created = metrics.get("created")
    if isinstance(created, int) and created > 0:
        return created
    return int(datetime.now(UTC).timestamp())


def _opaque_request_token(request_id: Any) -> str:
    """A short, NON-sequential token for a response id. A bare ``byte-<rowid>`` leaks
    request volume and is trivially enumerable; this prepends random entropy so two
    responses never share an id and the row id is not exposed in order."""
    return f"{secrets.token_hex(12)}{int(request_id) if str(request_id).isdigit() else 0:08x}" if request_id is not None else secrets.token_hex(16)


def _chat_completion_id(metrics: dict[str, Any]) -> str:
    """OpenAI-style opaque chat.completion id."""
    return f"chatcmpl-{_opaque_request_token(metrics.get('request_id'))}"


def _text_completion_id(metrics: dict[str, Any]) -> str:
    """OpenAI-style opaque text_completion id."""
    return f"cmpl-{_opaque_request_token(metrics.get('request_id'))}"


_TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens"}


def _finish_reason_is_truncated(metrics: dict[str, Any]) -> bool:
    """True when the upstream cut the response off at the token budget (vs. a clean stop). The
    provider's raw reason is carried out on ``metrics['finish_reason']`` (set in _record_chat_metrics)."""
    return str(metrics.get("finish_reason") or "").lower() in _TRUNCATED_FINISH_REASONS


def _normalize_finish_reason_openai(metrics: dict[str, Any], tool_calls: list[Any]) -> str:
    """OpenAI chat/completions finish_reason: tool_calls wins, then a real truncation surfaces as
    ``length`` (so a cut-off answer is not mislabelled ``stop``), otherwise ``stop``."""
    if tool_calls:
        return "tool_calls"
    return "length" if _finish_reason_is_truncated(metrics) else "stop"


def _normalize_stop_reason_anthropic(metrics: dict[str, Any], tool_calls: list[Any]) -> str:
    """Anthropic Messages stop_reason: tool_use wins, then a real truncation surfaces as
    ``max_tokens``, otherwise ``end_turn``."""
    if tool_calls:
        return "tool_use"
    return "max_tokens" if _finish_reason_is_truncated(metrics) else "end_turn"


async def _run_chat_pipeline(session: AsyncSession, request: ChatRequest, surface: str, org_id: int) -> tuple[str, dict[str, Any]]:
    await enforce_usage_quota(session, org_id)
    return await execute_chat(session, request, surface, org_id=org_id)


async def _sse_from_agentic_openai(content: str, metrics: dict[str, Any], model: str) -> AsyncIterator[bytes]:
    """Minimal OpenAI chat SSE re-emitter for a precomputed agentic result: a role-first content
    delta, the streamed tool_calls, then a terminal finish_reason + usage chunk and [DONE]. Keeps
    multi-turn agentic ON for streaming harnesses without a full token-level SSE refactor."""
    stream_id = _chat_completion_id(metrics)
    created = _created_ts(metrics)

    def _chunk(delta: dict[str, Any], finish_reason: str | None, *, usage: dict[str, Any] | None = None) -> bytes:
        body: dict[str, Any] = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": _resolved_model_echo(metrics, model),
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            body["usage"] = usage
        return f"data: {json.dumps(body)}\n\n".encode()

    tool_calls = metrics.get("tool_calls") or []
    yield _chunk({"role": "assistant", "content": content or ""}, None)
    if tool_calls:
        yield _chunk({"tool_calls": tool_calls}, None)
    finish_reason = _normalize_finish_reason_openai(metrics, tool_calls)
    usage: dict[str, Any] = {
        "prompt_tokens": metrics.get("tokens_in", 0),
        "completion_tokens": metrics.get("tokens_out", 0),
        "total_tokens": int(metrics.get("tokens_in", 0) or 0) + int(metrics.get("tokens_out", 0) or 0),
    }
    if finish_reason == "length":
        usage["byte_truncated"] = True
    yield _chunk({}, finish_reason, usage=usage)
    yield b"data: [DONE]\n\n"


async def _stream_chat_response(session: AsyncSession, request: ChatRequest, surface: str, org_id: int) -> StreamingResponse:
    await enforce_usage_quota(session, org_id)
    return StreamingResponse(execute_chat_stream(session, request, surface, org_id=org_id), media_type="text/event-stream")


async def _sse_from_agentic_anthropic(content: str, metrics: dict[str, Any], model: str) -> AsyncIterator[bytes]:
    """Minimal Anthropic Messages SSE re-emitter for a precomputed agentic result. Mirrors
    execute_messages_stream's framing (message_start -> a text block -> tool_use blocks ->
    message_delta -> message_stop) emitting the final content in one delta."""
    message_id = f"msg_{_opaque_request_token(metrics.get('request_id'))}"
    resolved = _resolved_model_echo(metrics, model)

    def sse(event: str, data: dict[str, Any]) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    yield sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": resolved,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )
    index = 0
    if content:
        yield sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}})
        yield sse("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": content}})
        yield sse("content_block_stop", {"type": "content_block_stop", "index": index})
        index += 1
    tool_calls = metrics.get("tool_calls") or []
    for call in tool_calls:
        fn = call.get("function") or {}
        try:
            arguments = json.loads(fn.get("arguments") or "{}")
        except Exception:
            arguments = {}
        yield sse(
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": str(call.get("id") or ""), "name": str(fn.get("name") or ""), "input": {}}},
        )
        yield sse("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": json.dumps(arguments)}})
        yield sse("content_block_stop", {"type": "content_block_stop", "index": index})
        index += 1
    stop_reason = _normalize_stop_reason_anthropic(metrics, tool_calls)
    yield sse(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"input_tokens": metrics.get("tokens_in", 0), "output_tokens": metrics.get("tokens_out", 0)}},
    )
    yield sse("message_stop", {"type": "message_stop"})


async def _stream_messages_response(session: AsyncSession, request: ChatRequest, org_id: int) -> StreamingResponse:
    await enforce_usage_quota(session, org_id)
    return StreamingResponse(execute_messages_stream(session, request, org_id=org_id), media_type="text/event-stream")


async def _completion_stream_events(
    session: AsyncSession,
    request: ChatRequest,
    org_id: int,
) -> AsyncIterator[bytes]:
    stream_id = f"cmpl_{secrets.token_hex(12)}"
    created = int(time.time())
    resolved_model = request.model
    emitted_indexes: set[int] = set()

    def chunk(
        choices: list[dict[str, Any]],
        *,
        usage: dict[str, int] | None = None,
    ) -> bytes:
        body: dict[str, Any] = {
            "id": stream_id,
            "object": "text_completion",
            "created": created,
            "model": resolved_model,
            "choices": choices,
        }
        if usage is not None:
            body["usage"] = usage
        return f"data: {json.dumps(body)}\n\n".encode()

    async for event in execute_chat_stream_events(
        session,
        request,
        "byte_completion_stream",
        org_id=org_id,
    ):
        if event.get("error"):
            upstream_body = str(event.get("upstream_error_body") or "")
            if upstream_body and int(event.get("error_status") or 0):
                yield f"data: {upstream_body}\n\n".encode()
                yield b"data: [DONE]\n\n"
                continue
            code = str(event.get("error") or "BYTE_GATEWAY_ERROR")
            detail = str(event.get("error_detail") or "").strip()
            body = {
                "error": {
                    "message": f"{code}: {detail}" if detail else code,
                    "type": "api_error",
                    "code": code,
                }
            }
            yield f"data: {json.dumps(body)}\n\n".encode()
            continue

        translated: list[dict[str, Any]] = []
        for raw_choice in event.get("choices") or []:
            if not isinstance(raw_choice, dict):
                continue
            index = int(raw_choice.get("index") or 0)
            emitted_indexes.add(index)
            delta = raw_choice.get("delta") if isinstance(raw_choice.get("delta"), dict) else {}
            translated.append(
                {
                    "index": index,
                    "text": str(delta.get("content") or raw_choice.get("text") or ""),
                    "logprobs": raw_choice.get("logprobs"),
                    "finish_reason": raw_choice.get("finish_reason"),
                }
            )
        if not translated and isinstance(event.get("delta"), str) and event["delta"]:
            emitted_indexes.add(0)
            translated.append(
                {
                    "index": 0,
                    "text": event["delta"],
                    "logprobs": None,
                    "finish_reason": None,
                }
            )
        if translated:
            yield chunk(translated)

        if event.get("done"):
            metrics = dict(event.get("metrics") or {})
            resolved_model = _resolved_model_echo(metrics, request.model)
            finish_reason = _normalize_finish_reason_openai(metrics, [])
            indexes = sorted(emitted_indexes) or [0]
            usage = {
                "prompt_tokens": max(0, int(metrics.get("tokens_in") or 0)),
                "completion_tokens": max(0, int(metrics.get("tokens_out") or 0)),
                "total_tokens": max(0, int(metrics.get("tokens_in") or 0))
                + max(0, int(metrics.get("tokens_out") or 0)),
            }
            yield chunk(
                [
                    {
                        "index": index,
                        "text": "",
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                    for index in indexes
                ],
                usage=usage,
            )
            yield b"data: [DONE]\n\n"


async def _stream_completion_response(
    session: AsyncSession,
    request: ChatRequest,
    org_id: int,
) -> StreamingResponse:
    await enforce_usage_quota(session, org_id)
    return StreamingResponse(
        _completion_stream_events(session, request, org_id),
        media_type="text/event-stream",
    )


async def _responses_stream_events(
    session: AsyncSession,
    request: ChatRequest,
    org_id: int,
) -> AsyncIterator[bytes]:
    response_id = f"resp_{secrets.token_hex(12)}"
    created_at = int(time.time())
    sequence_number = 0
    text_item_id = f"msg_{secrets.token_hex(12)}"
    text_parts: list[str] = []
    text_open = False
    text_output_index: int | None = None
    next_output_index = 0
    tool_items: dict[int, dict[str, Any]] = {}
    output_items: dict[int, dict[str, Any]] = {}

    def response_object(*, status: str, usage: dict[str, int] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "status": status,
            "model": request.model,
            "output": [output_items[index] for index in sorted(output_items)],
            "error": None,
            "incomplete_details": None,
        }
        if usage is not None:
            body["usage"] = usage
        return body

    def sse(event_type: str, body: dict[str, Any]) -> bytes:
        nonlocal sequence_number
        payload = {"type": event_type, "sequence_number": sequence_number, **body}
        sequence_number += 1
        return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()

    def normalized_fragments(event: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
        deltas: list[str] = []
        calls: list[dict[str, Any]] = []
        delta = event.get("delta")
        if isinstance(delta, str) and delta:
            deltas.append(delta)
        calls.extend(call for call in event.get("tool_calls") or [] if isinstance(call, dict))
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            choice_delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            content = choice_delta.get("content")
            if isinstance(content, str) and content:
                deltas.append(content)
            calls.extend(call for call in choice_delta.get("tool_calls") or [] if isinstance(call, dict))
        return deltas, calls

    failed = False
    native_passthrough = False
    synthetic_started = False
    async for event in execute_chat_stream_events(session, request, "byte_responses", org_id=org_id):
        raw_event = event.get("raw_event")
        if isinstance(raw_event, dict):
            native_passthrough = True
            event_type = str(raw_event.get("type") or "response.event")
            yield f"event: {event_type}\ndata: {json.dumps(raw_event)}\n\n".encode()
            continue
        if native_passthrough and event.get("done"):
            continue
        if not synthetic_started:
            synthetic_started = True
            yield sse(
                "response.created",
                {"response": response_object(status="in_progress")},
            )
        deltas, call_fragments = normalized_fragments(event)
        for delta in deltas:
            if not text_open:
                text_open = True
                text_output_index = next_output_index
                next_output_index += 1
                yield sse(
                    "response.output_item.added",
                    {
                        "output_index": text_output_index,
                        "item": {
                            "id": text_item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        },
                    },
                )
                yield sse(
                    "response.content_part.added",
                    {
                        "item_id": text_item_id,
                        "output_index": text_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []},
                    },
                )
            text_parts.append(delta)
            yield sse(
                "response.output_text.delta",
                {
                    "item_id": text_item_id,
                    "output_index": text_output_index,
                    "content_index": 0,
                    "delta": delta,
                    "logprobs": [],
                },
            )
        for fragment in call_fragments:
            call_index = int(fragment.get("index") or 0)
            function = fragment.get("function") if isinstance(fragment.get("function"), dict) else {}
            item = tool_items.get(call_index)
            if item is None:
                output_index = next_output_index
                next_output_index += 1
                item = {
                    "id": str(fragment.get("id") or f"fc_{secrets.token_hex(12)}"),
                    "call_id": str(fragment.get("id") or f"call_{secrets.token_hex(12)}"),
                    "type": "function_call",
                    "status": "in_progress",
                    "name": str(function.get("name") or ""),
                    "arguments": "",
                    "output_index": output_index,
                }
                tool_items[call_index] = item
                yield sse(
                    "response.output_item.added",
                    {
                        "output_index": output_index,
                        "item": {key: value for key, value in item.items() if key != "output_index"},
                    },
                )
            elif function.get("name"):
                item["name"] = f"{item['name']}{function['name']}"
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments:
                item["arguments"] = f"{item['arguments']}{arguments}"
                yield sse(
                    "response.function_call_arguments.delta",
                    {
                        "item_id": item["id"],
                        "output_index": item["output_index"],
                        "delta": arguments,
                    },
                )
        if event.get("error"):
            failed = True
            upstream_body = str(event.get("upstream_error_body") or "")
            if upstream_body and int(event.get("error_status") or 0):
                yield f"event: error\ndata: {upstream_body}\n\n".encode()
                continue
            code = str(event.get("error") or "BYTE_GATEWAY_ERROR")
            detail = str(event.get("error_detail") or "").strip()
            yield sse(
                "error",
                {
                    "code": code,
                    "message": f"{code}: {detail}" if detail else code,
                    "param": None,
                },
            )
        if event.get("done"):
            metrics = dict(event.get("metrics") or {})
            if failed:
                continue
            if text_open:
                text = "".join(text_parts)
                assert text_output_index is not None
                part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
                message_item = {
                    "id": text_item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part],
                }
                yield sse(
                    "response.output_text.done",
                    {
                        "item_id": text_item_id,
                        "output_index": text_output_index,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    },
                )
                yield sse(
                    "response.content_part.done",
                    {"item_id": text_item_id, "output_index": text_output_index, "content_index": 0, "part": part},
                )
                yield sse("response.output_item.done", {"output_index": text_output_index, "item": message_item})
                output_items[text_output_index] = message_item
            for item in sorted(tool_items.values(), key=lambda value: int(value["output_index"])):
                output_index = int(item.pop("output_index"))
                item["status"] = "completed"
                yield sse(
                    "response.function_call_arguments.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "name": item["name"],
                        "arguments": item["arguments"],
                    },
                )
                yield sse("response.output_item.done", {"output_index": output_index, "item": item})
                output_items[output_index] = dict(item)
            input_tokens = max(0, int(metrics.get("tokens_in") or 0))
            output_tokens = max(0, int(metrics.get("tokens_out") or 0))
            usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
            yield sse("response.completed", {"response": response_object(status="completed", usage=usage)})


async def _stream_responses_response(session: AsyncSession, request: ChatRequest, org_id: int) -> StreamingResponse:
    await enforce_usage_quota(session, org_id)
    return StreamingResponse(_responses_stream_events(session, request, org_id), media_type="text/event-stream")


async def _interactions_stream_events(
    session: AsyncSession, request: ChatRequest, org_id: int
) -> AsyncIterator[bytes]:
    interaction_id = f"v1_{secrets.token_urlsafe(18)}"
    emitted_native_completion = False
    output_index = 0
    async for event in execute_chat_stream_events(
        session, request, "byte_interactions", org_id=org_id
    ):
        raw_event = event.get("raw_event")
        if isinstance(raw_event, dict):
            event_type = str(raw_event.get("event_type") or "interaction.event")
            emitted_native_completion = emitted_native_completion or event_type == "interaction.completed"
            yield f"event: {event_type}\ndata: {json.dumps(raw_event)}\n\n".encode()
            continue
        if event.get("error"):
            upstream_body = str(event.get("upstream_error_body") or "")
            if upstream_body and int(event.get("error_status") or 0):
                yield f"event: error\ndata: {upstream_body}\n\n".encode()
                continue
            body = {
                "event_type": "error",
                "error": {
                    "code": str(event.get("error")),
                    "message": str(event.get("error_detail") or event.get("error")),
                },
            }
            yield f"event: error\ndata: {json.dumps(body)}\n\n".encode()
            continue
        delta = event.get("delta")
        if isinstance(delta, str) and delta:
            body = {
                "index": output_index,
                "delta": {"type": "text", "text": delta},
                "event_type": "step.delta",
            }
            yield f"event: step.delta\ndata: {json.dumps(body)}\n\n".encode()
        if event.get("done") and not emitted_native_completion:
            metrics = dict(event.get("metrics") or {})
            body = {
                "interaction": {
                    "id": interaction_id,
                    "object": "interaction",
                    "status": "completed",
                    "model": request.model,
                    "usage": {
                        "total_input_tokens": int(metrics.get("tokens_in") or 0),
                        "total_output_tokens": int(metrics.get("tokens_out") or 0),
                        "total_tokens": int(metrics.get("tokens_in") or 0)
                        + int(metrics.get("tokens_out") or 0),
                    },
                },
                "event_type": "interaction.completed",
            }
            yield f"event: interaction.completed\ndata: {json.dumps(body)}\n\n".encode()


async def _stream_interactions_response(
    session: AsyncSession, request: ChatRequest, org_id: int
) -> StreamingResponse:
    await enforce_usage_quota(session, org_id)
    return StreamingResponse(
        _interactions_stream_events(session, request, org_id),
        media_type="text/event-stream",
    )


def _gemini_parts_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    return "\n".join(
        str(part.get("text") or "")
        for part in parts
        if isinstance(part, dict) and part.get("text") is not None
    ).strip()


def _generate_to_chat_request(
    model: str,
    payload: dict[str, Any],
    *,
    stream: bool,
) -> ChatRequest:
    messages: list[dict[str, Any]] = []
    system = payload.get("systemInstruction")
    if isinstance(system, dict):
        system_text = _gemini_parts_text(system.get("parts"))
        if system_text:
            messages.append({"role": "system", "content": system_text})

    pending_calls: dict[str, list[str]] = {}
    contents = payload.get("contents") if isinstance(payload.get("contents"), list) else []
    for content_index, content in enumerate(contents):
        if not isinstance(content, dict):
            continue
        role = "assistant" if str(content.get("role") or "user") == "model" else "user"
        text_parts: list[str] = []
        media_parts: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        parts = content.get("parts") if isinstance(content.get("parts"), list) else []
        for part_index, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if part.get("text") is not None:
                text_parts.append(str(part.get("text") or ""))
                continue
            inline = part.get("inlineData") if isinstance(part.get("inlineData"), dict) else {}
            if inline.get("data") and str(inline.get("mimeType") or "").startswith("image/"):
                media_parts.append(
                    {
                        "type": "image_url",
                        "image_url": f"data:{inline['mimeType']};base64,{inline['data']}",
                    }
                )
                continue
            file_data = part.get("fileData") if isinstance(part.get("fileData"), dict) else {}
            if file_data.get("fileUri") and str(file_data.get("mimeType") or "").startswith("image/"):
                media_parts.append(
                    {"type": "image_url", "image_url": str(file_data["fileUri"])}
                )
                continue
            function_call = part.get("functionCall") if isinstance(part.get("functionCall"), dict) else {}
            if function_call:
                name = str(function_call.get("name") or "")
                call_id = str(function_call.get("id") or f"call_{content_index}_{part_index}")
                pending_calls.setdefault(name, []).append(call_id)
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(
                                function_call.get("args") or {},
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        },
                    }
                )
                continue
            function_response = part.get("functionResponse") if isinstance(part.get("functionResponse"), dict) else {}
            if function_response:
                name = str(function_response.get("name") or "")
                queued = pending_calls.get(name) or []
                call_id = str(function_response.get("id") or (queued.pop(0) if queued else f"call_{content_index}_{part_index}"))
                tool_results.append(
                    {
                        "role": "tool",
                        "name": name,
                        "tool_call_id": call_id,
                        "content": json.dumps(
                            function_response.get("response") or {},
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    }
                )
        text = "\n".join(value for value in text_parts if value).strip()
        if calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": calls,
                }
            )
        elif text or media_parts:
            content_value: str | list[dict[str, Any]] = text
            if media_parts:
                content_value = ([{"type": "text", "text": text}] if text else []) + media_parts
            messages.append({"role": role, "content": content_value})
        messages.extend(tool_results)

    if not any(message.get("role") in {"user", "tool"} for message in messages):
        raise ValueError("BYTE_GENERATE_CONTENT_REQUIRED")

    tools: list[dict[str, Any]] = []
    for slab in payload.get("tools") if isinstance(payload.get("tools"), list) else []:
        if not isinstance(slab, dict):
            continue
        declarations = slab.get("functionDeclarations")
        for declaration in declarations if isinstance(declarations, list) else []:
            if not isinstance(declaration, dict) or not declaration.get("name"):
                continue
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(declaration["name"]),
                        "description": str(declaration.get("description") or ""),
                        "parameters": declaration.get("parameters")
                        if isinstance(declaration.get("parameters"), dict)
                        else {"type": "object", "properties": {}},
                    },
                }
            )
    tool_config = payload.get("toolConfig") if isinstance(payload.get("toolConfig"), dict) else {}
    calling = tool_config.get("functionCallingConfig") if isinstance(tool_config.get("functionCallingConfig"), dict) else {}
    mode = str(calling.get("mode") or "AUTO").upper()
    allowed = calling.get("allowedFunctionNames") if isinstance(calling.get("allowedFunctionNames"), list) else []
    tool_choice: str | dict[str, Any] | None = None
    if mode == "NONE":
        tool_choice = "none"
    elif mode == "ANY" and len(allowed) == 1:
        tool_choice = {"type": "function", "function": {"name": str(allowed[0])}}
    elif mode == "ANY":
        tool_choice = "required"
    elif tools:
        tool_choice = "auto"

    generation = payload.get("generationConfig") if isinstance(payload.get("generationConfig"), dict) else {}
    return ChatRequest(
        model=str(model or "auto"),
        messages=messages,
        temperature=generation.get("temperature"),
        top_p=generation.get("topP"),
        top_k=generation.get("topK"),
        max_tokens=generation.get("maxOutputTokens"),
        stop=generation.get("stopSequences"),
        seed=generation.get("seed"),
        n=generation.get("candidateCount"),
        tools=tools or None,
        tool_choice=tool_choice,
        stream=stream,
        byte_native_api_surface="generate",
        byte_native_payload=copy.deepcopy(payload),
    )


async def _generate_stream_events(
    session: AsyncSession,
    request: ChatRequest,
    org_id: int,
) -> AsyncIterator[bytes]:
    async for event in execute_chat_stream_events(
        session,
        request,
        "byte_generate",
        org_id=org_id,
    ):
        raw_event = event.get("raw_event")
        if isinstance(raw_event, dict):
            yield f"data: {json.dumps(raw_event)}\n\n".encode()
            continue
        if event.get("error"):
            upstream_body = str(event.get("upstream_error_body") or "")
            if upstream_body:
                yield f"data: {upstream_body}\n\n".encode()
            else:
                body = {
                    "error": {
                        "code": int(event.get("error_status") or 500),
                        "message": str(event.get("error_detail") or event.get("error")),
                        "status": str(event.get("error")),
                    }
                }
                yield f"data: {json.dumps(body)}\n\n".encode()
            continue
        delta = str(event.get("delta") or "")
        if delta:
            body = {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": delta}]},
                        "index": 0,
                    }
                ]
            }
            yield f"data: {json.dumps(body)}\n\n".encode()


async def _stream_generate_response(
    session: AsyncSession,
    request: ChatRequest,
    org_id: int,
) -> StreamingResponse:
    await enforce_usage_quota(session, org_id)
    return StreamingResponse(
        _generate_stream_events(session, request, org_id),
        media_type="text/event-stream",
    )


def _generate_object(
    content: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    input_tokens = max(0, int(metrics.get("tokens_in") or 0))
    output_tokens = max(0, int(metrics.get("tokens_out") or 0))
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": content}]},
                "finishReason": str(metrics.get("finish_reason") or "STOP").upper(),
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": input_tokens,
            "candidatesTokenCount": output_tokens,
            "totalTokenCount": input_tokens + output_tokens,
        },
    }


def _responses_content_parts(content: Any) -> str | list[dict[str, Any]]:
    """Normalize a Responses content value into what ByteMessage understands. A bare string
    stays a string. A typed-part list is passed through preserving structure -- text parts
    (input_text/output_text/text) and image parts (input_image/image_url) flow into the
    multimodal content list ByteMessage's validator flattens text from and stashes images on,
    so vision savings fire instead of being collapsed to text. A text-only list folds to a
    string so ordinary turns serialize unchanged."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        has_nontext = False
        for item in content:
            if isinstance(item, str):
                parts.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                kind = str(item.get("type") or "")
                if kind in {"input_text", "output_text", "text"}:
                    parts.append({"type": "text", "text": str(item.get("text") or "")})
                elif kind in {"input_image", "image_url"}:
                    has_nontext = True
                    # Responses carries the ref under image_url (str or {url}) or a bare image_url string.
                    parts.append({"type": "image_url", "image_url": item.get("image_url") if item.get("image_url") is not None else item.get("url")})
        if not parts:
            return ""
        if not has_nontext:
            return "\n".join(str(p.get("text") or "") for p in parts).strip()
        return parts
    return ""


def _responses_text_parts(content: Any) -> str:
    """Text-only flatten of a Responses content value (for items that never carry images,
    e.g. function_call_output). Joins text out of a bare string or typed-part list."""
    flat = _responses_content_parts(content)
    if isinstance(flat, str):
        return flat
    return "\n".join(str(p.get("text") or "") for p in flat if p.get("type") == "text").strip()


def _responses_to_chat_request(payload: dict[str, Any]) -> ChatRequest:
    """Normalize an OpenAI Responses body into a ChatRequest, PRESERVING structure so the
    carve-out decoupling, tool-result cache, and vision savings fire for Responses-API harnesses.
    ``input`` is a string (one user turn) or a list of typed items: message/role items map to
    that role with text+image content; ``function_call`` -> an assistant turn carrying tool_calls;
    ``function_call_output`` -> a role 'tool' turn keyed by its call id. Top-level ``instructions``
    becomes a leading system message; ``max_output_tokens`` maps to max_tokens.
    Raises BYTE_RESPONSES_EMPTY when there is no user/tool turn to answer."""
    messages: list[dict[str, Any]] = []
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        if raw_input:
            messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "")
            if itype == "function_call":
                # An assistant tool-call turn: native tool_calls so the engine/cache/trajectory
                # see real tool structure (arguments stay the provider-shaped JSON string).
                args = item.get("arguments")
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": str(item.get("call_id") or item.get("id") or ""),
                                "type": "function",
                                "function": {"name": str(item.get("name") or ""), "arguments": args if isinstance(args, str) else json.dumps(args or {})},
                            }
                        ],
                    }
                )
                continue
            if itype == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "content": _responses_text_parts(item.get("output")),
                        "tool_call_id": str(item.get("call_id") or item.get("id") or ""),
                    }
                )
                continue
            role = str(item.get("role") or "user")
            content = _responses_content_parts(item.get("content"))
            if content:
                messages.append({"role": role, "content": content})
    if not any(m.get("role") in ("user", "tool") for m in messages):
        raise ValueError("BYTE_RESPONSES_EMPTY")
    stop = payload.get("stop")
    metadata = payload.get("metadata")
    raw_tools = payload.get("tools")
    tools: list[dict[str, Any]] | None = None
    if isinstance(raw_tools, list):
        tools = []
        for tool in raw_tools:
            if not isinstance(tool, dict):
                raise ValueError("BYTE_RESPONSES_TOOL_INVALID")
            if str(tool.get("type") or "function") != "function":
                tools.append(copy.deepcopy(tool))
                continue
            function = tool.get("function") if isinstance(tool.get("function"), dict) else None
            if function is None and tool.get("name"):
                function = {
                    key: value
                    for key, value in tool.items()
                    if key in {"name", "description", "parameters", "strict"}
                }
            if not function or not str(function.get("name") or "").strip():
                raise ValueError("BYTE_RESPONSES_TOOL_INVALID")
            tools.append({"type": "function", "function": function})
    tool_choice = payload.get("tool_choice")
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function" and tool_choice.get("name"):
        tool_choice = {
            "type": "function",
            "function": {"name": str(tool_choice["name"])},
        }
    extras = {
        key: value
        for key, value in payload.items()
        if key
        not in {
            "model",
            "input",
            "instructions",
            "temperature",
            "top_p",
            "max_output_tokens",
            "max_tokens",
            "stop",
            "tools",
            "tool_choice",
            "metadata",
            "stream",
            "parallel_tool_calls",
            "reasoning",
            "text",
        }
    }
    reasoning = payload.get("reasoning") if isinstance(payload.get("reasoning"), dict) else {}
    text_config = payload.get("text") if isinstance(payload.get("text"), dict) else {}
    return ChatRequest(
        model=str(payload.get("model") or "byte-default"),
        messages=messages,
        temperature=payload.get("temperature"),
        top_p=payload.get("top_p"),
        max_tokens=payload.get("max_output_tokens") if payload.get("max_output_tokens") is not None else payload.get("max_tokens"),
        stop=stop if isinstance(stop, str | list) else None,
        # Responses function tools are function-compatible enough to pass through; services normalizes.
        tools=tools,
        tool_choice=tool_choice,
        parallel_tool_calls=payload.get("parallel_tool_calls"),
        reasoning_effort=str(reasoning.get("effort")) if reasoning.get("effort") is not None else None,
        verbosity=str(text_config.get("verbosity")) if text_config.get("verbosity") is not None else None,
        metadata=metadata if isinstance(metadata, dict) else {},
        stream=bool(payload.get("stream")),
        byte_native_api_surface="responses",
        byte_native_payload=copy.deepcopy(payload),
        **extras,
    )


def _interactions_content(value: Any) -> str | list[dict[str, Any]]:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    parts: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "")
        if kind == "text":
            parts.append({"type": "text", "text": str(item.get("text") or "")})
        elif kind == "image":
            if item.get("data"):
                mime = str(item.get("mime_type") or "image/png")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{item['data']}"
                        },
                    }
                )
            elif item.get("uri"):
                parts.append(
                    {"type": "image_url", "image_url": {"url": str(item["uri"])}}
                )
    if not parts:
        return ""
    if all(part.get("type") == "text" for part in parts):
        return "\n".join(str(part.get("text") or "") for part in parts)
    return parts


def _interactions_to_chat_request(payload: dict[str, Any]) -> ChatRequest:
    messages: list[dict[str, Any]] = []
    system = payload.get("system_instruction")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        step_items = any(
            isinstance(item, dict)
            and str(item.get("type") or "")
            in {"user_input", "model_output", "function_call", "function_result"}
            for item in raw_input
        )
        if not step_items:
            content = _interactions_content(raw_input)
            if content:
                messages.append({"role": "user", "content": content})
        for item in raw_input if step_items else []:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type") or "")
            if kind in {"user_input", "model_output"}:
                content = _interactions_content(item.get("content"))
                if content:
                    messages.append(
                        {
                            "role": "user" if kind == "user_input" else "assistant",
                            "content": content,
                        }
                    )
            elif kind == "function_call":
                arguments = item.get("arguments")
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": str(item.get("id") or item.get("call_id") or ""),
                                "type": "function",
                                "function": {
                                    "name": str(item.get("name") or ""),
                                    "arguments": arguments
                                    if isinstance(arguments, str)
                                    else json.dumps(arguments or {}),
                                },
                            }
                        ],
                    }
                )
            elif kind == "function_result":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or item.get("id") or ""),
                        "content": str(item.get("result") or item.get("output") or ""),
                    }
                )
    if not any(message.get("role") in {"user", "tool"} for message in messages):
        raise ValueError("BYTE_INTERACTIONS_INPUT_REQUIRED")
    config = payload.get("generation_config") if isinstance(payload.get("generation_config"), dict) else {}
    return ChatRequest(
        model=str(payload.get("model") or "byte-default"),
        messages=messages,
        temperature=config.get("temperature"),
        top_p=config.get("top_p"),
        top_k=config.get("top_k"),
        max_tokens=config.get("max_output_tokens"),
        stop=config.get("stop_sequences"),
        tools=payload.get("tools") if isinstance(payload.get("tools"), list) else None,
        metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
        store=payload.get("store") if isinstance(payload.get("store"), bool) else None,
        stream=bool(payload.get("stream")),
        byte_native_api_surface="interactions",
        byte_native_payload=copy.deepcopy(payload),
    )


def _interactions_object(content: str, metrics: dict[str, Any], model: str) -> dict[str, Any]:
    input_tokens = int(metrics.get("tokens_in") or 0)
    output_tokens = int(metrics.get("tokens_out") or 0)
    return {
        "id": f"v1_{_opaque_request_token(metrics.get('request_id'))}",
        "status": "completed",
        "object": "interaction",
        "model": _resolved_model_echo(metrics, model),
        "usage": {
            "total_tokens": input_tokens + output_tokens,
            "total_input_tokens": input_tokens,
            "total_output_tokens": output_tokens,
        },
        "steps": [
            {
                "type": "model_output",
                "content": [{"type": "text", "text": content}],
            }
        ],
    }


def _responses_object(content: str, metrics: dict[str, Any], model: str) -> dict[str, Any]:
    """Build a minimal OpenAI Responses object from a completed chat result. Tool calls map to
    ``function_call`` output items; the text answer to a ``message`` item with an output_text part."""
    output: list[dict[str, Any]] = []
    if content:
        output.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": content}]})
    for call in metrics.get("tool_calls") or []:
        fn = call.get("function") or {}
        output.append({"type": "function_call", "name": fn.get("name") or "", "arguments": fn.get("arguments") or "", "call_id": call.get("id") or ""})
    return {
        "id": f"resp_{_opaque_request_token(metrics.get('request_id'))}",
        "object": "response",
        "created": _created_ts(metrics),
        "model": _resolved_model_echo(metrics, model),
        "output": output,
        "usage": {"input_tokens": metrics.get("tokens_in", 0), "output_tokens": metrics.get("tokens_out", 0)},
    }


async def _attachment_not_ready_error(request: Request, exc: Exception) -> Response:
    """Map AttachmentNotReady (raised anywhere under a non-streaming chat path) to a 409
    with the stable machine code BYTE_ATTACHMENT_NOT_READY. Routed through
    _gateway_http_error so /v1/* callers get the OpenAI/Anthropic error envelope and
    control-plane routes keep the plain {detail: ...} shape."""
    return await _gateway_http_error(request, StarletteHTTPException(status_code=409, detail="BYTE_ATTACHMENT_NOT_READY"))


async def _gateway_http_error(request: Request, exc: StarletteHTTPException) -> Response:
    """Shape every gateway (/v1/*) HTTP error into an envelope OpenAI/Anthropic-compatible
    clients and SDKs (opencode, Cursor, Cline, Continue, Zed, Aider, litellm, the OpenAI and
    Anthropic SDKs) can parse, instead of a bare {detail:...}. Covers auth, not-found, and
    provider errors uniformly across every harness and native provider. Control-plane
    (/api/v1/*) routes keep FastAPI's default response, and the detail key is preserved by
    the helpers so first-party callers are unaffected."""
    if request.url.path.startswith("/v1beta/"):
        code = exc.detail if isinstance(exc.detail, str) else "BYTE_GATEWAY_ERROR"
        return _google_error(code, exc.status_code)
    if request.url.path.startswith("/v1/"):
        code = exc.detail if isinstance(exc.detail, str) else "BYTE_GATEWAY_ERROR"
        if request.url.path.startswith("/v1/messages"):
            return _anthropic_error(code, exc.status_code)
        return _openai_error(code, exc.status_code)
    return await http_exception_handler(request, exc)


def _validation_message_and_param(exc: RequestValidationError) -> tuple[str, str]:
    """Turn FastAPI's structured validation errors into one human message + the offending
    field path, the way OpenAI/Anthropic clients expect (a single string, not an array)."""
    errors = exc.errors() if hasattr(exc, "errors") else []
    if not errors:
        return "invalid request body", ""
    first = errors[0]
    raw_loc = first.get("loc") or ()
    # Drop the leading "body"/"query" frame so the param reads like the client's field name.
    parts = [str(p) for p in raw_loc if str(p) not in {"body", "query", "path"}]
    param = ".".join(parts)
    msg = str(first.get("msg") or "invalid value")
    message = f"{param}: {msg}" if param else msg
    return message, param


async def _gateway_validation_error(request: Request, exc: RequestValidationError) -> Response:
    """BYTE-053: request-body validation on a gateway (/v1/*) route returns the OpenAI/Anthropic
    error envelope (error{message,type:invalid_request_error,code,param}) at HTTP 400 -- not
    FastAPI's default 422 {detail:[...]} array, which OpenAI-compatible clients cannot parse and
    which uses the wrong status. Control-plane (/api/*) routes keep FastAPI's default 422 so
    first-party tooling and the existing API contract are unchanged."""
    path = request.url.path
    if not path.startswith(("/v1/", "/v1beta/")):
        from fastapi.exception_handlers import request_validation_exception_handler

        return await request_validation_exception_handler(request, exc)
    message, param = _validation_message_and_param(exc)
    # Map the schema's machine codes to a stable client-facing code; default to a generic one.
    code = message.split(":", 1)[0].strip() if message.upper().startswith("BYTE_") else "invalid_request_error"
    error_obj: dict[str, Any] = {"message": message, "type": "invalid_request_error", "code": code}
    if param:
        error_obj["param"] = param
    if path.startswith("/v1/messages"):
        # Anthropic shape: top-level {type:error, error:{...}}.
        return JSONResponse(status_code=400, content={"type": "error", "error": error_obj, "detail": code})
    if path.startswith("/v1beta/"):
        return _google_error(code, 400, message=message)
    return JSONResponse(status_code=400, content={"error": error_obj, "detail": code})


def _client_integration(request: Request | None) -> str:
    if request is None:
        return ""
    explicit = request.headers.get("x-byte-client", "").strip().lower()
    if explicit:
        return "".join(char for char in explicit if char.isalnum() or char in {"-", "_", "."})[:80]
    user_agent = request.headers.get("user-agent", "").lower()
    for label in ("opencode", "cline", "cursor", "continue", "aider", "litellm", "openai"):
        if label in user_agent:
            return label
    return "openai-compatible"


async def _key_model_alias(session: AsyncSession, key: ByteClientKey) -> str:
    scoped = str(getattr(key, "model_alias", "") or "").strip()
    query = select(ByteAlias).where(ByteAlias.org_id == key.org_id, ByteAlias.enabled.is_(True)).order_by(ByteAlias.id.asc())
    if scoped:
        alias = (await session.execute(query.where(ByteAlias.alias == scoped).limit(1))).scalar_one_or_none()
        if alias is None:
            raise HTTPException(status_code=409, detail="BYTE_KEY_MODEL_DISABLED")
        return alias.alias
    aliases = list((await session.execute(query.limit(2))).scalars())
    if len(aliases) != 1:
        raise HTTPException(status_code=409, detail="BYTE_KEY_MODEL_SCOPE_REQUIRED")
    return aliases[0].alias


async def _apply_key_scope(payload: ChatRequest, key: ByteClientKey, session: AsyncSession, request: Request | None = None) -> None:
    if request is not None and not isinstance(
        (payload.model_extra or {}).get("byte_native_payload"), dict
    ):
        try:
            raw_payload = await request.json()
        except (TypeError, ValueError, json.JSONDecodeError):
            raw_payload = None
        if isinstance(raw_payload, dict):
            path = request.url.path.lower()
            inbound_surface = (
                "generate"
                if path.endswith((":generatecontent", ":streamgeneratecontent"))
                else "responses"
                if path.endswith("/responses")
                else "messages"
                if path.endswith("/messages")
                else "interactions"
                if path.endswith("/interactions")
                else "completions"
                if path.endswith("/completions") and "/chat/" not in path
                else "chat"
            )
            payload.byte_native_payload = copy.deepcopy(raw_payload)
            if not (payload.model_extra or {}).get("byte_native_api_surface"):
                payload.byte_native_api_surface = inbound_surface
    selected_model = await _key_model_alias(session, key)
    requested_model = str(payload.model or "auto").strip()
    if requested_model in {"", "auto"}:
        payload.model = selected_model
    elif requested_model != selected_model:
        raise HTTPException(status_code=400, detail="BYTE_MODEL_SCOPE_MISMATCH")
    harness = str(getattr(key, "harness", "") or "legacy")[:80]
    integration = harness if harness != "legacy" else _client_integration(request)
    metadata = dict(payload.metadata or {})
    metadata["_byte_client"] = {
        "key_id": int(getattr(key, "id", 0) or 0),
        "key_name": str(getattr(key, "name", "") or "")[:160],
        "key_prefix": str(getattr(key, "key_prefix", "") or "")[:32],
        "harness": harness,
        "model_alias": selected_model,
        "integration": integration,
        "principal_id": str(getattr(key, "principal_id", "") or ""),
        "team_id": str(getattr(key, "team_id", "") or ""),
        "cost_center_id": str(getattr(key, "cost_center_id", "") or ""),
        "key_type": str(getattr(key, "key_type", "person") or "person"),
        "scope": {"tool": integration, "model": selected_model},
    }
    if request is not None:
        session_id = str(request.headers.get("x-byte-session-id") or "").strip()
        idempotency_key = str(request.headers.get("idempotency-key") or "").strip()
        if session_id:
            metadata["_byte_session_id"] = session_id[:128]
        if idempotency_key:
            metadata["_byte_idempotency_key"] = idempotency_key[:200]
    payload.metadata = metadata


def _json_value(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw or "")
    except Exception:
        return fallback


class RequestOutBilled(RequestOut):
    bcu_total: float = 0.0
    bcu_fee_usd: float = 0.0
    customer_bill_usd: float = 0.0
    byte_supplier_cost_usd: float = 0.0
    pass_through_usd: float = 0.0
    premium_usd: float = 0.0
    value_share_usd: float = 0.0
    invoice_currency: str = ""
    effective_price_per_mtok: float = 0.0
    client_integration: str = ""
    client_key_id: int = 0
    client_key_name: str = ""
    client_key_prefix: str = ""
    client_harness: str = ""
    client_model_alias: str = ""
    client_scope: dict[str, Any] = Field(default_factory=dict)


def _request_billing_fields(item: ByteRequest) -> dict[str, Any]:
    customer_bill_usd = float(money.from_micro_usd(int(item.customer_bill_micro_usd or 0)))
    total_tokens = int(item.tokens_in or 0) + int(item.tokens_out or 0)
    effective_price = customer_bill_usd / (total_tokens / 1_000_000.0) if total_tokens else 0.0
    return {
        "bcu_total": float(int(item.bcu_total_micro or 0)) / 1_000_000.0,
        "bcu_fee_usd": float(money.from_micro_usd(int(item.bcu_fee_micro_usd or 0))),
        "customer_bill_usd": customer_bill_usd,
        "byte_supplier_cost_usd": float(money.from_micro_usd(int(item.byte_supplier_cost_micro_usd or 0))),
        "pass_through_usd": float(money.from_micro_usd(int(item.pass_through_micro_usd or 0))),
        "premium_usd": float(money.from_micro_usd(int(item.premium_micro_usd or 0))),
        "value_share_usd": float(money.from_micro_usd(int(item.value_share_micro_usd or 0))),
        "invoice_currency": str(item.invoice_currency or ""),
        "effective_price_per_mtok": float(effective_price),
    }


def request_out(item: ByteRequest) -> RequestOutBilled:
    forensics = _json_value(item.forensics_json, {})
    forensics = forensics if isinstance(forensics, dict) else {}
    client = forensics.get("client") if isinstance(forensics.get("client"), dict) else {}
    scope = client.get("scope") if isinstance(client.get("scope"), dict) else {}
    attribution = _json_value(item.attribution_json, {})
    layers = _json_value(item.optimization_layers_json, [])
    timings = _json_value(item.stage_timings_json, {})
    return RequestOutBilled(
        **_request_billing_fields(item),
        client_integration=str(client.get("integration") or ""),
        client_key_id=int(client.get("key_id") or 0),
        client_key_name=str(client.get("key_name") or ""),
        client_key_prefix=str(client.get("key_prefix") or ""),
        client_harness=str(client.get("harness") or item.harness or ""),
        client_model_alias=str(client.get("model_alias") or item.selected_alias or ""),
        client_scope=scope,
        id=item.id,
        surface=item.surface,
        alias=item.alias,
        selected_alias=item.selected_alias,
        status=item.status,
        error_code=item.error_code,
        latency_ms=item.latency_ms,
        ttft_ms=item.ttft_ms,
        provider_latency_ms=item.provider_latency_ms,
        byte_overhead_ms=item.byte_overhead_ms,
        tokens_in=item.tokens_in,
        tokens_out=item.tokens_out,
        cost_usd=item.cost_usd,
        raw_cost_usd=item.raw_cost_usd,
        byte_cost_usd=item.byte_cost_usd,
        savings_usd=item.savings_usd,
        cost_reduction_pct=item.cost_reduction_pct,
        measurement_basis=item.measurement_basis,
        usage_source=item.usage_source,
        quality_gate_state=item.quality_gate_state,
        quality_result=item.quality_result,
        method_ids=[str(value) for value in _json_value(item.method_ids_json, []) if str(value)],
        method_family=item.method_family,
        opportunity_state=item.opportunity_state,
        no_opportunity_reason=item.no_opportunity_reason,
        attribution=attribution if isinstance(attribution, dict) else {},
        baseline_alias=item.baseline_alias,
        byte_alias=item.byte_alias,
        endpoint_identity=item.endpoint_identity,
        endpoint_identity_match=item.endpoint_identity_match,
        harness=item.harness,
        provider_call_skipped=item.provider_call_skipped,
        physical_input_tokens_removed=item.physical_input_tokens_removed,
        cache_skipped_input_tokens=item.cache_skipped_input_tokens,
        cache_skipped_output_tokens=item.cache_skipped_output_tokens,
        provider_cached_input_tokens=item.provider_cached_input_tokens,
        provider_cache_write_input_tokens=item.provider_cache_write_input_tokens,
        provider_cached_discount_usd=item.provider_cached_discount_usd,
        cache_layer=item.cache_layer,
        coalesced_requests=item.coalesced_requests,
        price_snapshot_id=item.price_snapshot_id,
        pricing_status=item.pricing_status,
        input_price_per_million=item.input_price_per_million,
        output_price_per_million=item.output_price_per_million,
        billing_currency=item.billing_currency,
        batch_job_id=item.batch_job_id,
        stage_timings_ms=timings if isinstance(timings, dict) else {},
        optimization_layers=[value for value in layers if isinstance(value, dict)] if isinstance(layers, list) else [],
        forensics=forensics,
        created_at=serialize_dt(item.created_at),
    )


def workflow_out(item: ByteWorkflowRun) -> WorkflowRunOut:
    import json

    return WorkflowRunOut(
        id=item.id,
        workflow_key=item.workflow_key,
        status=item.status,
        summary=json.loads(item.summary_json or "{}"),
        created_at=serialize_dt(item.created_at),
    )


def _extract_bearer_token(
    authorization: str | None,
    x_api_key: str | None,
    api_key_header: str | None = None,
    google_api_key: str | None = None,
) -> tuple[str | None, bool]:
    """Resolve the raw API key the caller presented and whether any credential was present.

    Auth scheme contract (BYTE-073):
      * Authorization must use the ``Bearer`` scheme, CASE-INSENSITIVELY (``Bearer`` /
        ``bearer`` / ``BEARER`` all accepted) -- the bare ``Authorization: <key>`` form is
        rejected, and a non-Bearer scheme is a malformed (present) credential.
      * The ``x-api-key`` and ``api-key`` headers carry the raw key with no scheme and are
        accepted as-is.

    Returns (token, credential_present). ``token`` is None when no usable key was supplied;
    ``credential_present`` is True when the caller DID send an Authorization/x-api-key value
    (so the route can answer "wrong key" (invalid_api_key) vs "no key" (BYTE_KEY_REQUIRED))."""
    if x_api_key and x_api_key.strip():
        return x_api_key.strip(), True
    if api_key_header and api_key_header.strip():
        return api_key_header.strip(), True
    if google_api_key and google_api_key.strip():
        return google_api_key.strip(), True
    if authorization and authorization.strip():
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), True
        # A present-but-malformed Authorization (no Bearer scheme, or empty token).
        return None, True
    return None, False


async def require_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
    api_key_header: str | None = Header(default=None, alias="api-key"),
    google_api_key: str | None = Header(default=None, alias="x-goog-api-key"),
    session: AsyncSession = Depends(get_session),
) -> ByteClientKey:
    token, credential_present = _extract_bearer_token(
        authorization,
        x_api_key,
        api_key_header,
        google_api_key,
    )
    if token is None:
        # No usable key at all -> BYTE_KEY_REQUIRED; a present-but-malformed credential
        # (bare key, wrong scheme) is reported as an invalid key, not as "no key".
        raise HTTPException(status_code=401, detail="BYTE_INVALID_API_KEY" if credential_present else "BYTE_KEY_REQUIRED")
    key = await resolve_client_key(session, token)
    if key is None:
        # The key was supplied but does not resolve (revoked/expired/typo): invalid_api_key,
        # distinct from the absent-key BYTE_KEY_REQUIRED so clients can tell them apart.
        raise HTTPException(status_code=401, detail="BYTE_INVALID_API_KEY")
    return key


# --- /v1/embeddings support --------------------------------------------------------
# Adapter profiles that speak the OpenAI-compatible {input,model} -> {data:[{embedding}]} embeddings
# shape. byte_compatible is the OpenAI family; voyage / jina are detected by base_url host below.
_EMBEDDINGS_CAPABLE_ADAPTERS = {"byte_compatible", "byte_adapter", "byte_auto"}
_EMBEDDINGS_HOST_MARKERS = ("openai", "voyageai", "voyage", "jina", "mistral", "cohere", "together", "deepinfra", "nomic")


def _embeddings_provider_label(base_url: str, adapter_profile: str) -> str:
    """Stable cache provider label for an embeddings connection: prefer the host so identical text
    embedded via the same provider dedups across orgs, falling back to the adapter profile."""
    try:
        from .native_adapters import _breaker_host

        host = _breaker_host(base_url)
        if host:
            return host
    except Exception:
        pass
    return adapter_profile or "byte_compatible"


async def _resolve_embeddings_connection(session: AsyncSession, org_id: int) -> dict[str, Any] | None:
    """Return the org's embeddings-capable connection as a transport dict, or None.

    Picks the most recent connection whose adapter is OpenAI-compatible OR whose base_url host is a
    known embeddings provider (voyage / jina / etc.). When BYTE_EMBEDDINGS_DEFAULT_PROVIDER is set it
    is preferred as a host/adapter hint. Decryption mirrors the rest of the codebase (Fernet); a row
    that fails to decrypt is skipped so a single bad row never breaks the surface."""
    result = await session.execute(select(ByteModelConnection).where(ByteModelConnection.org_id == org_id).order_by(ByteModelConnection.id.desc()))
    rows = list(result.scalars())
    if not rows:
        return None
    default_hint = get_settings().embeddings_default_provider.lower().strip()

    def _decode(row: ByteModelConnection) -> dict[str, Any] | None:
        try:
            base_url = decrypt_text(row.base_url_cipher) if row.base_url_cipher else ""
            secret_key = decrypt_text(row.secret_cipher) if row.secret_cipher else ""
        except ValueError:
            return None
        return {
            "base_url": (base_url or "").rstrip("/"),
            "secret_key": secret_key,
            "adapter_profile": row.adapter_profile or "byte_compatible",
        }

    def _is_capable(conn: dict[str, Any]) -> bool:
        adapter = str(conn.get("adapter_profile") or "")
        host = str(conn.get("base_url") or "").lower()
        if adapter in _EMBEDDINGS_CAPABLE_ADAPTERS:
            return True
        return any(marker in host for marker in _EMBEDDINGS_HOST_MARKERS)

    # First pass: honour the env default-provider hint (host or adapter match).
    if default_hint:
        for row in rows:
            conn = _decode(row)
            if conn is None:
                continue
            host = str(conn.get("base_url") or "").lower()
            adapter = str(conn.get("adapter_profile") or "").lower()
            if default_hint in host or default_hint == adapter:
                return conn
    # Second pass: any embeddings-capable connection (most recent first).
    for row in rows:
        conn = _decode(row)
        if conn is not None and _is_capable(conn):
            return conn
    return None


def _embeddings_input_texts(raw: Any) -> list[str]:
    """Normalize the OpenAI ``input`` field (str | list[str] | list[int-token]) to a list of strings.
    A list of token ids is joined defensively so the call still produces a single vector per row."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        if raw and all(isinstance(item, int) for item in raw):
            return [" ".join(str(item) for item in raw)]
        texts: list[str] = []
        for item in raw:
            if isinstance(item, list):
                texts.append(" ".join(str(token) for token in item))
            else:
                texts.append(str(item))
        return texts
    return [str(raw)]


def _local_embed_texts(texts: list[str], model: str) -> list[list[float]] | None:
    """Embed via the local CPU ONNX embedder, or None when it is unavailable / unimportable.

    The embedder is strictly optional (it returns None on a model-less box) and already memoizes
    through the embedding cache, so this is a thin wrapper that never raises: an import error or any
    runtime failure degrades to None and the caller returns BYTE_EMBEDDINGS_NOT_CONFIGURED."""
    if not get_settings().rag_embedder_path:
        # Opt-in only: without a configured ONNX embedder path the local path stays off so the
        # surface returns BYTE_EMBEDDINGS_NOT_CONFIGURED rather than serving low-fidelity vectors.
        return None
    try:
        from byte_rag import embedder as _embedder
    except Exception:
        return None
    try:
        if not _embedder.available():
            return None
        vectors = _embedder.embed_texts(texts, model_ref=model)
    except Exception:
        return None
    if vectors is None:
        return None
    return [[float(v) for v in vec] for vec in vectors]


def _encode_embedding(vector: list[float], encoding_format: str) -> Any:
    """Serialize one embedding per the OpenAI ``encoding_format``: a plain float list, or for
    ``base64`` the little-endian float32 packing base64-encoded. The cache always stores floats, so
    base64 is purely a response encoding and never changes what is cached or the vector dimensions."""
    if encoding_format == "base64":
        import base64 as _b64
        import struct as _struct

        return _b64.b64encode(_struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    return vector


async def _record_embeddings_usage(
    session: AsyncSession,
    *,
    org_id: int,
    api_key: ByteClientKey,
    alias: ByteAlias,
    provider_input_tokens: int,
    usage_state: str,
    latency_ms: int,
    endpoint_identity_value: str,
    payload_hash_value: str,
    certification_id: str,
    applied: bool,
    duplicate_items_removed: int,
    asset_items_total: int,
    cache_items_served: int,
) -> dict[str, Any]:
    """Record provider-reported embedding usage without estimating savings."""
    try:
        plan = await _org_plan_slug(session, org_id)
        mode = await _org_provider_mode(session, org_id)
        rate_card = await _resolve_bcu_rate_card(session, org_id, plan)
        trusted_tokens = max(0, int(provider_input_tokens)) if usage_state == "trusted" else 0
        quote = await billing_quote_for_alias(session, trusted_tokens, 0, alias)
        byte_cost_usd = float(quote.get("cost_usd") or 0.0)
        meter = byte_bcu.meter_embedding(
            plan=plan,
            per_bcu_rate_usd=rate_card.get("rate_usd"),
            input_tokens=trusted_tokens,
            cache_read_tokens=0,
            provider_supplier_cost_micro_usd=money.to_micro_usd(byte_cost_usd),
            provider_mode=mode,
            billable=bool(api_key.active),
        )
        record_fields = {
            **meter.as_record_fields(),
            "byte_supplier_cost_micro_usd": money.to_micro_usd(byte_cost_usd),
            "bcu_rate_snapshot_id": str(rate_card.get("snapshot_id") or ""),
            "invoice_currency": get_settings().billing_currency_default.upper(),
            "_meter": meter,
        }
        direct_cost_usd = byte_cost_usd
        savings_usd = 0.0
        measurement_basis = "none"
        provider_skipped = cache_items_served > 0 and trusted_tokens == 0
        attribution = {
            "measurement_basis": measurement_basis,
            "usage_state": usage_state,
            "endpoint_identity_match": True,
            "physical_input_tokens_removed": 0,
            "cache_skipped_input_tokens": 0,
            "paired_measurement": {},
            "methods": {
                "byte_asset_ledger": {
                    "applied": applied,
                    "duplicate_items_removed": duplicate_items_removed,
                    "cache_items_served": cache_items_served,
                    "measurement_basis": measurement_basis,
                    "measured_savings_usd": savings_usd,
                }
            },
        }
        record = ByteRequest(
            org_id=org_id,
            surface="byte_embeddings",
            alias=alias.alias,
            selected_alias=alias.alias,
            status="ok",
            latency_ms=max(0, int(latency_ms)),
            tokens_in=trusted_tokens,
            tokens_out=0,
            cost_usd=byte_cost_usd,
            raw_cost_usd=direct_cost_usd,
            byte_cost_usd=byte_cost_usd,
            savings_usd=savings_usd,
            cost_reduction_pct=(
                savings_usd / direct_cost_usd * 100.0 if direct_cost_usd > 0 else 0.0
            ),
            measurement_basis=measurement_basis,
            method_family="exact_endpoint",
            opportunity_state="optimized" if applied else "no_safe_opportunity",
            no_opportunity_reason="" if applied else "no_exact_duplicate_embedding",
            method_ids_json=json.dumps(["byte_asset_ledger"] if applied else []),
            attribution_json=json.dumps(attribution, sort_keys=True),
            baseline_alias=alias.alias,
            byte_alias=alias.alias,
            endpoint_identity=endpoint_identity_value,
            endpoint_identity_match=True,
            harness=str(api_key.harness or ""),
            client_key_id=api_key.id,
            principal_id=str(api_key.principal_id or ""),
            team_id=str(api_key.team_id or ""),
            cost_center_id=str(api_key.cost_center_id or ""),
            attribution_confidence="exact",
            direct_input_tokens=trusted_tokens,
            actual_input_tokens=trusted_tokens,
            theoretical_saving_ceiling_pct=(
                duplicate_items_removed / max(1, asset_items_total) * 100.0
            ),
            certification_ids_json=json.dumps(
                [certification_id] if certification_id else []
            ),
            transform_regions_json=json.dumps(["embeddings"] if applied else []),
            quality_gate_state="passed",
            quality_result="passed",
            usage_source="provider_reported" if usage_state == "trusted" else "usage_untrusted",
            provider_call_skipped=provider_skipped,
            cache_layer="hit" if provider_skipped else "miss",
            forensics_json=json.dumps(
                {
                    "exact_endpoint": {
                        "endpoint_identity": endpoint_identity_value,
                        "direct_payload_hash": payload_hash_value,
                        "identity_match": True,
                    },
                    "measurement": attribution,
                },
                sort_keys=True,
            ),
            price_snapshot_id=str(quote.get("price_snapshot_id") or ""),
            pricing_status=str(quote.get("pricing_status") or "pending"),
            input_price_per_million=float(quote.get("input_price_per_million") or 0.0),
            output_price_per_million=float(quote.get("output_price_per_million") or 0.0),
            billing_currency=str(quote.get("billing_currency") or "USD"),
            **_record_fields_for_columns(record_fields),
        )
        session.add(record)
        await session.flush()
        session.add(
            ByteRequestMethodEffect(
                org_id=org_id,
                request_id=record.id,
                gate_cell_id=None,
                certification_id=certification_id,
                method_id="byte_asset_ledger",
                method_version=METHOD_REGISTRY["byte_asset_ledger"].version,
                eligibility_state="eligible" if applied else "ineligible",
                activation_state="active_exact",
                applied=applied,
                no_opportunity_reason="" if applied else "no_exact_duplicate_embedding",
                measurement_basis=measurement_basis,
                usage_state=usage_state,
                physical_input_tokens_removed=0,
                cache_skipped_input_tokens=0,
                provider_cached_input_tokens=0,
                provider_cache_write_input_tokens=0,
                measured_savings_usd=savings_usd,
                overhead_ms=0.0,
                quality_result="passed",
                endpoint_identity_match=True,
                telemetry_json=json.dumps(
                    {
                        "duplicate_items_removed": duplicate_items_removed,
                        "cache_items_served": cache_items_served,
                    },
                    sort_keys=True,
                ),
            )
        )
        await record_usage_ledger(session, org_id=org_id, request_id=record.id, surface="byte_embeddings", record_fields=record_fields)
        await session.commit()
        return {
            "request_id": record.id,
            "measurement_basis": measurement_basis,
            "savings_usd": savings_usd,
            "raw_cost_usd": direct_cost_usd,
            "byte_cost_usd": byte_cost_usd,
        }
    except Exception:
        with contextlib.suppress(Exception):
            await session.rollback()
        return {
            "request_id": None,
            "measurement_basis": "none",
            "savings_usd": 0.0,
            "raw_cost_usd": 0.0,
            "byte_cost_usd": 0.0,
        }


def create_app() -> FastAPI:
    settings = get_settings()
    # redirect_slashes=False: Starlette's default 307 redirect on a trailing-slash
    # mismatch (POST /v1/chat/completions/) downgraded https->http behind the proxy and
    # made redirect-following clients (requests/axios/Go) re-send the Bearer key over
    # cleartext http. With it off, a trailing-slash /v1/* simply 404s (handled into the
    # OpenAI/Anthropic error envelope) -- the key is never re-transmitted over http.
    app = FastAPI(title="Byte API", version="3.0.0", lifespan=lifespan, redirect_slashes=False)
    configure_security(app, settings)
    app.add_exception_handler(StarletteHTTPException, _gateway_http_error)
    app.add_exception_handler(RequestValidationError, _gateway_validation_error)
    app.add_exception_handler(AttachmentNotReady, _attachment_not_ready_error)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Minimal, public liveness probe. Returns only {status: ok} -- no engine, adapter,
        plan, or model state -- so an anonymous caller (or load balancer) learns nothing about
        the internal configuration. The verbose /api/v1/health is auth-gated below."""
        return {"status": "ok"}

    @app.get("/api/v1/health")
    async def health(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(optional_user)) -> dict[str, Any]:
        db_status = "ready"
        try:
            await session.execute(select(ByteEndpoint).limit(1))
        except Exception:
            db_status = "unavailable"
        # BYTE-019: the verbose engine/adapter/plan/model/base-url state is internal config and
        # must not be disclosed to an ANONYMOUS caller. An unauthenticated request gets only a
        # minimal liveness summary (status + database reachability); the full breakdown is
        # returned only to an authenticated org member.
        if current is None:
            return {
                "status": "ready" if db_status == "ready" else "degraded",
                "database": db_status,
                "signup_disabled": get_settings().signup_disabled,
            }

        async def _probe(awaitable: Any) -> Any:
            # A health probe must never crash the endpoint. Any sub-system error degrades that
            # component instead of bubbling a 500, which would flap the ALB target group.
            try:
                return await awaitable
            except Exception:
                return "unavailable"

        gateway_status = await _probe(sidecar_health())
        alias_query = select(func.count()).select_from(ByteAlias).where(ByteAlias.enabled.is_(True))
        if getattr(current, "org_id", None):
            alias_query = alias_query.where(ByteAlias.org_id == current.org_id)
        provider_count = int((await session.execute(alias_query)).scalar_one() or 0)
        engine_status_value = {
            "status": "ready" if provider_count else "needs_model",
            "configured": provider_count > 0,
            "enabled_models": provider_count,
        }
        kv_status_value = await _probe(kv_cache_health(session, org_id=getattr(current, "org_id", None)))

        def module_status(value: Any) -> str:
            if isinstance(value, dict):
                status = str(value.get("status") or "ready")
                if status in {"unconfigured", "needs_model"} and value.get("configured") is not True:
                    return "ready"
                return status
            return {"unconfigured": "ready", "needs_model": "ready", "not_installed": "ready"}.get(str(value or "ready"), str(value or "ready"))

        top_level = {
            "database": db_status,
            "gateway": module_status(gateway_status),
            "engine": module_status(engine_status_value),
            "kv_cache": module_status(kv_status_value),
        }
        ready = all(value in {"ready", "ok", "running"} for value in top_level.values())
        return {
            "status": "ready" if ready else "degraded",
            "database": db_status,
            "gateway": str(gateway_status or "ready"),
            "engine": engine_status_value,
            "kv_cache": kv_status_value,
            "engine_status": top_level["engine"],
            "kv_cache_status": top_level["kv_cache"],
            "details": {"engine": engine_status_value, "kv_cache": kv_status_value},
        }

    @app.get("/api/v1/runtime")
    async def runtime(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(optional_user)) -> dict[str, Any]:
        alias_query = select(func.count()).select_from(ByteAlias).where(ByteAlias.enabled.is_(True))
        if getattr(current, "org_id", None):
            alias_query = alias_query.where(ByteAlias.org_id == current.org_id)
        provider_count = int((await session.execute(alias_query)).scalar_one() or 0)
        return {
            "logo": ">b_",
            "icon": ">b_",
            "engine": ["Byte Native Providers"] if provider_count else [],
            "modules": [
                "Byte Native Providers",
                "Byte Cache Lattice",
                "Byte Causal Context",
                "Byte Tool Graph",
                "Byte Asset Ledger",
                "Byte Exact Work",
                "Byte Verbatim Rail",
                "Byte Exact Endpoint Proof",
            ],
        }

    @app.post("/api/v1/endpoints", response_model=EndpointOut)
    async def add_endpoint(payload: EndpointCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> EndpointOut:
        try:
            item = await create_endpoint(session, payload.label, payload.endpoint_url, payload.secret_key, payload.adapter_profile, org_id=getattr(current, "org_id", None))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return endpoint_out(item)

    @app.get("/api/v1/endpoints", response_model=list[EndpointOut])
    async def list_endpoints(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[EndpointOut]:
        query = select(ByteEndpoint).order_by(ByteEndpoint.id.desc())
        if current:
            query = query.where(ByteEndpoint.org_id == current.org_id)
        result = await session.execute(query)
        return [endpoint_out(item) for item in result.scalars()]

    @app.post("/api/v1/aliases", response_model=AliasOut)
    async def add_alias(payload: AliasCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> AliasOut:
        try:
            item = await create_alias(
                session, payload.endpoint_id, payload.alias, payload.model_ref, payload.input_price_per_million, payload.output_price_per_million, org_id=getattr(current, "org_id", None)
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return alias_out(item)

    @app.get("/api/v1/aliases", response_model=list[AliasOut])
    async def list_aliases(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[AliasOut]:
        query = select(ByteAlias).order_by(ByteAlias.id.desc())
        if current:
            query = query.where(ByteAlias.org_id == current.org_id)
        result = await session.execute(query)
        return [alias_out(item) for item in result.scalars()]

    @app.post("/api/v1/keys", response_model=None)
    async def add_key(
        payload: KeyCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        # Optional Idempotency-Key: a retry with the same key + same body returns the SAME prior
        # response (tagged "replayed": true) instead of minting a second key; the same key with a
        # different body is a 409 conflict. Without the header the path is byte-identical to today.
        org_id = getattr(current, "org_id", 0) or 0
        idem_key = (idempotency_key or "").strip()
        fingerprint = idempotency_fingerprint(payload.model_dump()) if idem_key else ""
        if idem_key:
            outcome = idempotency_lookup("keys", org_id, idem_key, fingerprint)
            if outcome is not None:
                if outcome["status"] == "conflict":
                    raise HTTPException(status_code=409, detail="BYTE_IDEMPOTENCY_KEY_CONFLICT")
                return {**outcome["response"], "replayed": True}
        if not is_supported_harness(payload.harness):
            raise HTTPException(status_code=400, detail="BYTE_HARNESS_NOT_SUPPORTED")
        try:
            await resolve_alias(session, payload.model_alias, org_id=org_id)
        except LookupError as exc:
            raise HTTPException(status_code=400, detail="BYTE_KEY_MODEL_NOT_ENABLED") from exc
        principal_id = payload.principal_id.strip() or (current.id if current else "")
        if current and principal_id != current.id and current.role not in {"owner", "admin"}:
            raise HTTPException(status_code=403, detail="BYTE_PRINCIPAL_ASSIGNMENT_FORBIDDEN")
        principal = await session.get(BytePrincipal, principal_id) if principal_id else None
        if principal is None and current and principal_id == current.id:
            principal = BytePrincipal(
                id=current.id,
                org_id=current.org_id,
                user_id=current.id,
                principal_key=current.email.lower(),
                principal_type="person",
                display_name=current.email,
                email=current.email,
            )
            session.add(principal)
            await session.flush()
        if principal is None or principal.org_id != org_id:
            raise HTTPException(status_code=400, detail="BYTE_KEY_PRINCIPAL_REQUIRED")
        if payload.key_type != principal.principal_type:
            raise HTTPException(status_code=400, detail="BYTE_KEY_PRINCIPAL_TYPE_MISMATCH")
        organization = await session.get(Organization, org_id)
        if (
            organization is not None
            and str(organization.plan or "").lower() == "enterprise"
            and not payload.team_id
        ):
            raise HTTPException(status_code=400, detail="BYTE_ENTERPRISE_KEY_TEAM_REQUIRED")
        if payload.team_id:
            team = await session.get(ByteTeam, payload.team_id)
            if team is None or team.org_id != org_id or not team.active:
                raise HTTPException(status_code=400, detail="BYTE_KEY_TEAM_INVALID")
        if payload.cost_center_id:
            cost_center = await session.get(ByteCostCenter, payload.cost_center_id)
            if cost_center is None or cost_center.org_id != org_id or not cost_center.active:
                raise HTTPException(status_code=400, detail="BYTE_KEY_COST_CENTER_INVALID")
        raw, record = await create_client_key(
            session,
            payload.name,
            created_by=current.id if current else "",
            org_id=getattr(current, "org_id", None),
            harness=payload.harness,
            model_alias=payload.model_alias,
            principal_id=principal.id,
            team_id=payload.team_id,
            cost_center_id=payload.cost_center_id,
            key_type=payload.key_type,
        )
        response = KeyCreateOut(key=raw, record=key_out(record)).model_dump()
        if idem_key:
            idempotency_store("keys", org_id, idem_key, fingerprint, response, settings.idempotency_ttl_seconds)
        return response

    @app.get("/api/v1/keys", response_model=list[KeyOut])
    async def list_keys(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[KeyOut]:
        query = select(ByteClientKey).order_by(ByteClientKey.id.desc())
        if current:
            query = query.where(ByteClientKey.org_id == current.org_id)
        result = await session.execute(query)
        return [key_out(item) for item in result.scalars()]

    @app.delete("/api/v1/keys/{key_id}")
    async def delete_key(key_id: int, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, str]:
        record = await session.get(ByteClientKey, key_id)
        if record is None or (current is not None and record.org_id != current.org_id):
            raise HTTPException(status_code=404, detail="BYTE_KEY_NOT_FOUND")
        await session.delete(record)
        await session.commit()
        return {"status": "deleted", "id": str(key_id)}

    @app.post("/api/v1/keys/{key_id}/rotate", response_model=KeyCreateOut)
    async def rotate_key(key_id: int, body: KeyRotate | None = None, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> KeyCreateOut:
        _ = body
        try:
            raw, record = await rotate_client_key(session, key_id, org_id=getattr(current, "org_id", 0) or 0)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_KEY_NOT_FOUND")
        return KeyCreateOut(key=raw, record=key_out(record))

    @app.post("/api/v1/plan", response_model=None)
    async def create_workload_plan(
        payload: dict[str, Any],
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Compile a coding task or recorded session into an exact-endpoint plan."""
        task = str(payload.get("task") or "").strip()
        if not task and not payload.get("from_session"):
            raise HTTPException(status_code=400, detail="BYTE_WORKLOAD_PLAN_TASK_REQUIRED")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        return await build_workload_plan(
            session,
            int(org_id),
            task=task,
            model=(str(payload.get("model")) if payload.get("model") else None),
            from_session=(str(payload.get("from_session")) if payload.get("from_session") else None),
        )

    @app.post("/api/v1/plan/{plan_ref}/execute", response_model=None)
    async def execute_workload_plan_endpoint(
        plan_ref: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Execute a signed exact-endpoint plan and reconcile it by request id."""
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            return await execute_workload_plan(session, int(org_id), plan_ref)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_WORKLOAD_PLAN_NOT_FOUND")

    @app.post("/api/v1/plan/verify", response_model=None)
    async def verify_workload_plan_endpoint(
        payload: dict[str, Any],
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Verify a plan with a same-model paired measurement."""
        task = str(payload.get("task") or "").strip()
        if not task:
            raise HTTPException(status_code=400, detail="BYTE_WORKLOAD_PLAN_TASK_REQUIRED")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            return await verify_workload_plan(
                session,
                int(org_id),
                task=task,
                model_alias=str(payload.get("model") or "") or None,
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ALIAS_NOT_CONFIGURED")

    @app.get("/api/v1/runs", response_model=None)
    async def list_run_bundles(
        limit: int = 50,
        label: str | None = None,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """F-proof recorder: list the org's recorded run bundles (newest first). The recorder
        is ON by default, so this returns the bundles teed from the org's agentic / streamed
        sessions. ``label`` filters to bundles recorded under that session label."""
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        cap = max(1, min(int(limit or 50), 200))
        # When filtering by label, scan a wider window before capping so a sparse label is not
        # limited away by the page size.
        bundles = await byte_recorder.list_bundles(session, int(org_id), limit=200 if label else cap)
        if label:
            bundles = [b for b in bundles if str((b or {}).get("label") or "") == label][:cap]
        return {"object": "list", "data": bundles}

    @app.get("/api/v1/runs/{bundle_id}", response_model=None)
    async def get_run_bundle(
        bundle_id: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """F-proof recorder: fetch ONE recorded run bundle (org-scoped) in the rendered contract."""
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            return await byte_recorder.get_bundle(session, int(org_id), str(bundle_id))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_RUN_BUNDLE_NOT_FOUND")

    @app.post("/api/v1/run-diff", response_model=None)
    async def run_diff_endpoint(
        payload: dict[str, Any],
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Replay a recorded bundle through the exact endpoint with recorded tool results pinned,
        then diff cost / latency /
        tool-call-sequence / output-similarity over N samples (mean +/- 95% CI, never
        byte-exact). Returns a signed run-diff envelope."""
        bundle_id = str(payload.get("bundle_id") or "").strip()
        if not bundle_id:
            raise HTTPException(status_code=400, detail="BYTE_RUN_DIFF_BUNDLE_REQUIRED")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            return await byte_run_diff.run_diff(
                session,
                int(org_id),
                bundle_id=bundle_id,
                samples=(int(payload["samples"]) if str(payload.get("samples") or "").strip().isdigit() else None),
                method_id=str(payload.get("method_id") or "byte_exact_work"),
                generated_at=datetime.now(UTC).isoformat(),
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_RUN_BUNDLE_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/workflow-runs", response_model=list[WorkflowRunOut], dependencies=[Depends(require_user_or_dev)])
    async def workflow_runs(session: AsyncSession = Depends(get_session)) -> list[WorkflowRunOut]:
        return [workflow_out(item) for item in await list_workflow_runs(session)]

    @app.get("/api/v1/brand-scan")
    async def brand_scan() -> dict[str, Any]:
        return brand_scan_summary()

    @app.post("/api/v1/chat/complete", response_model=ChatCompleteOut)
    async def chat_complete(
        payload: ChatRequest,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> ChatCompleteOut:
        if payload.stream:
            raise HTTPException(status_code=400, detail="BYTE_STREAM_REQUIRES_COMPATIBLE_ENDPOINT")
        try:
            content, metrics = await execute_chat(session, payload, "byte_compatible", org_id=getattr(current, "org_id", None))
        except LookupError as exc:
            code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
            status_code = 404 if code in {"BYTE_MODEL_DISABLED", "BYTE_MODEL_NOT_FOUND"} else 503
            raise HTTPException(status_code=status_code, detail=code) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return ChatCompleteOut(content=content, byte={"metrics": metrics})

    @app.get("/v1", response_model=None)
    async def compatible_root() -> JSONResponse:
        """Bare GET /v1: not an API surface. Return the OpenAI 404 envelope so a client
        that hits the API root learns it is wrong, instead of (in front of the web app)
        being handed dashboard HTML with a 200 -- which looks like a working endpoint."""
        return _openai_error("BYTE_NOT_FOUND", 404, message="not found; use /v1/chat/completions, /v1/messages, /v1/models, or /v1/embeddings")

    @app.get("/v1/models", response_model=None)
    async def compatible_models(
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any]:
        model_alias = await _key_model_alias(session, api_key)
        created = int(datetime.now(UTC).timestamp())
        return {
            "object": "list",
            "data": [{"id": model_alias, "object": "model", "created": created, "owned_by": "byte"}],
        }

    @app.get("/v1/models/{model_id:path}", response_model=None)
    async def compatible_model(
        model_id: str,
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | JSONResponse:
        model_alias = await _key_model_alias(session, api_key)
        if model_id not in {"auto", model_alias}:
            return _openai_error("BYTE_MODEL_NOT_FOUND", 404, message="the requested model is not enabled for this key")
        return {
            "id": model_alias,
            "object": "model",
            "created": int(datetime.now(UTC).timestamp()),
            "owned_by": "byte",
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def compatible_chat(
        payload: ChatRequest, request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)
    ) -> dict[str, Any] | StreamingResponse | JSONResponse:
        await _apply_key_scope(payload, api_key, session, request)
        if payload.stream:
            try:
                return await _stream_chat_response(session, payload, "byte_compatible", api_key.org_id)
            except LookupError as exc:
                return _lookup_error_response(exc)
            except ValueError as exc:
                return _value_error_response(exc)
        try:
            content, metrics = await _run_chat_pipeline(session, payload, "byte_compatible", api_key.org_id)
        except LookupError as exc:
            return _lookup_error_response(exc)
        except ValueError as exc:
            return _value_error_response(exc)
        if metrics.get("status") == "error":
            return _chat_error_response(metrics)
        tool_calls = metrics.get("tool_calls") or []
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        finish_reason = _normalize_finish_reason_openai(metrics, tool_calls)
        usage: dict[str, Any] = {"prompt_tokens": metrics["tokens_in"], "completion_tokens": metrics["tokens_out"], "total_tokens": metrics["tokens_in"] + metrics["tokens_out"]}
        if finish_reason == "length":
            usage["byte_truncated"] = True
        provider_choices = metrics.get("provider_choices")
        if isinstance(provider_choices, list) and provider_choices:
            choices = []
            for index, raw_choice in enumerate(provider_choices):
                if not isinstance(raw_choice, dict):
                    continue
                choice = dict(raw_choice)
                choice["index"] = int(choice.get("index", index))
                choices.append(choice)
        else:
            choices = [{"index": 0, "message": message, "finish_reason": finish_reason}]
        return {
            "id": _chat_completion_id(metrics),
            "object": "chat.completion",
            "created": _created_ts(metrics),
            "model": _resolved_model_echo(metrics, payload.model),
            "choices": choices,
            "usage": usage,
        }

    @app.post("/v1/completions", response_model=None)
    async def compatible_completion(
        payload: dict[str, Any], http_request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)
    ) -> dict[str, Any] | StreamingResponse | JSONResponse:
        prompt = payload.get("prompt", "")
        prompt_text = (
            prompt
            if isinstance(prompt, str)
            else json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
        )
        stop = payload.get("stop")
        metadata = payload.get("metadata")
        extras = {
            key: value
            for key, value in payload.items()
            if key
            not in {
                "model",
                "prompt",
                "temperature",
                "max_tokens",
                "max_completion_tokens",
                "top_p",
                "stop",
                "tools",
                "tool_choice",
                "metadata",
                "stream",
                "byte_native_api_surface",
                "byte_native_prompt",
            }
        }
        request = ChatRequest(
            model=str(payload.get("model") or "byte-default"),
            messages=[{"role": "user", "content": prompt_text}],
            temperature=payload.get("temperature"),
            # max_completion_tokens is an accepted alias for max_tokens here too.
            max_tokens=payload.get("max_tokens"),
            max_completion_tokens=payload.get("max_completion_tokens"),
            top_p=payload.get("top_p"),
            stop=stop if isinstance(stop, str | list) else None,
            tools=payload.get("tools") if isinstance(payload.get("tools"), list) else None,
            tool_choice=payload.get("tool_choice"),
            metadata=metadata if isinstance(metadata, dict) else {},
            stream=bool(payload.get("stream")),
            byte_native_api_surface="completions",
            byte_native_prompt=prompt,
            **extras,
        )
        await _apply_key_scope(request, api_key, session, http_request)
        if request.stream:
            try:
                return await _stream_completion_response(session, request, api_key.org_id)
            except LookupError as exc:
                return _lookup_error_response(exc)
            except ValueError as exc:
                return _value_error_response(exc)
        try:
            content, metrics = await _run_chat_pipeline(session, request, "byte_completion", api_key.org_id)
        except LookupError as exc:
            return _lookup_error_response(exc)
        except ValueError as exc:
            return _value_error_response(exc)
        if metrics.get("status") == "error":
            return _chat_error_response(metrics)
        finish_reason = _normalize_finish_reason_openai(metrics, [])
        usage: dict[str, Any] = {"prompt_tokens": metrics["tokens_in"], "completion_tokens": metrics["tokens_out"], "total_tokens": metrics["tokens_in"] + metrics["tokens_out"]}
        if finish_reason == "length":
            usage["byte_truncated"] = True
        provider_choices = metrics.get("provider_choices")
        if isinstance(provider_choices, list) and provider_choices:
            choices = []
            for index, raw_choice in enumerate(provider_choices):
                if not isinstance(raw_choice, dict):
                    continue
                raw_message = raw_choice.get("message") if isinstance(raw_choice.get("message"), dict) else {}
                choices.append(
                    {
                        **{key: value for key, value in raw_choice.items() if key != "message"},
                        "index": int(raw_choice.get("index", index)),
                        "text": str(raw_choice.get("text") or raw_message.get("content") or ""),
                    }
                )
        else:
            choices = [{"index": 0, "text": content, "finish_reason": finish_reason}]
        return {
            "id": _text_completion_id(metrics),
            "object": "text_completion",
            "created": _created_ts(metrics),
            "model": _resolved_model_echo(metrics, request.model),
            "choices": choices,
            "usage": usage,
        }

    @app.post("/v1/messages", response_model=None)
    async def compatible_messages(
        payload: dict[str, Any], http_request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)
    ) -> dict[str, Any] | StreamingResponse | JSONResponse:
        try:
            request = anthropic_to_chat_request(payload)
        except ValueError as exc:
            return _anthropic_error(str(exc), 400)
        await _apply_key_scope(request, api_key, session, http_request)
        if request.stream:
            try:
                return await _stream_messages_response(session, request, api_key.org_id)
            except LookupError as exc:
                return _lookup_error_response(exc, anthropic=True)
            except ValueError as exc:
                return _value_error_response(exc, anthropic=True)
        try:
            content, metrics = await _run_chat_pipeline(session, request, "byte_messages_compat", api_key.org_id)
        except LookupError as exc:
            return _lookup_error_response(exc, anthropic=True)
        except ValueError as exc:
            return _value_error_response(exc, anthropic=True)
        if metrics.get("status") == "error":
            return _chat_error_response(metrics, anthropic=True)
        native_response = metrics.get("native_response")
        if isinstance(native_response, dict):
            return native_response
        tool_calls = metrics.get("tool_calls") or []
        blocks: list[dict[str, Any]] = []
        if content:
            blocks.append({"type": "text", "text": content})
        for call in tool_calls:
            fn = call.get("function") or {}
            try:
                arguments = json.loads(fn.get("arguments") or "{}")
            except Exception:
                arguments = {}
            blocks.append({"type": "tool_use", "id": call.get("id") or "", "name": fn.get("name") or "", "input": arguments})
        if not blocks:
            blocks = [{"type": "text", "text": content}]
        stop_reason = _normalize_stop_reason_anthropic(metrics, tool_calls)
        usage: dict[str, Any] = {"input_tokens": metrics["tokens_in"], "output_tokens": metrics["tokens_out"]}
        if stop_reason == "max_tokens":
            usage["byte_truncated"] = True
        return {
            "id": f"msg_{_opaque_request_token(metrics.get('request_id'))}",
            "type": "message",
            "role": "assistant",
            "created": _created_ts(metrics),
            "model": _resolved_model_echo(metrics, str(payload.get("model") or request.model)),
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage,
        }

    @app.post("/v1/responses", response_model=None)
    async def compatible_responses(
        payload: dict[str, Any], http_request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)
    ) -> dict[str, Any] | StreamingResponse | JSONResponse:
        """OpenAI Responses surface backed by the exact-endpoint execution pipeline."""
        try:
            request = _responses_to_chat_request(payload)
        except ValueError as exc:
            return _openai_error(str(exc), 400)
        await _apply_key_scope(request, api_key, session, http_request)
        if request.stream:
            try:
                return await _stream_responses_response(session, request, api_key.org_id)
            except LookupError as exc:
                return _lookup_error_response(exc)
            except ValueError as exc:
                return _value_error_response(exc)
        try:
            content, metrics = await _run_chat_pipeline(session, request, "byte_responses", api_key.org_id)
        except LookupError as exc:
            return _lookup_error_response(exc)
        except ValueError as exc:
            return _value_error_response(exc)
        if metrics.get("status") == "error":
            return _chat_error_response(metrics)
        native_response = metrics.get("native_response")
        if isinstance(native_response, dict):
            return native_response
        return _responses_object(content, metrics, request.model)

    @app.post("/v1/interactions", response_model=None)
    async def native_interactions(
        payload: dict[str, Any],
        http_request: Request,
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | StreamingResponse | JSONResponse:
        """Gemini Interactions surface with exact native request and response preservation."""
        try:
            request = _interactions_to_chat_request(payload)
        except ValueError as exc:
            return _openai_error(str(exc), 400)
        await _apply_key_scope(request, api_key, session, http_request)
        if request.stream:
            try:
                return await _stream_interactions_response(
                    session, request, api_key.org_id
                )
            except LookupError as exc:
                return _lookup_error_response(exc)
            except ValueError as exc:
                return _value_error_response(exc)
        try:
            content, metrics = await _run_chat_pipeline(
                session, request, "byte_interactions", api_key.org_id
            )
        except LookupError as exc:
            return _lookup_error_response(exc)
        except ValueError as exc:
            return _value_error_response(exc)
        if metrics.get("status") == "error":
            return _chat_error_response(metrics)
        native_response = metrics.get("native_response")
        if isinstance(native_response, dict):
            return native_response
        return _interactions_object(content, metrics, request.model)

    async def run_native_generate(
        *,
        model: str,
        payload: dict[str, Any],
        http_request: Request,
        session: AsyncSession,
        api_key: ByteClientKey,
        stream: bool,
    ) -> dict[str, Any] | StreamingResponse | Response:
        try:
            request = _generate_to_chat_request(model, payload, stream=stream)
        except ValueError as exc:
            return _google_error(str(exc), 400)
        await _apply_key_scope(request, api_key, session, http_request)
        if stream:
            try:
                return await _stream_generate_response(session, request, api_key.org_id)
            except LookupError as exc:
                code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
                return _google_error(
                    code,
                    404 if code in {"BYTE_MODEL_DISABLED", "BYTE_MODEL_NOT_FOUND"} else 503,
                )
            except ValueError as exc:
                code = str(exc) or "BYTE_BAD_REQUEST"
                status_code = _BYTE_ERROR_STATUS.get(code, 400)
                return _google_error(
                    code,
                    status_code,
                    message="internal error" if status_code >= 500 else code,
                )
        try:
            content, metrics = await _run_chat_pipeline(
                session,
                request,
                "byte_generate",
                api_key.org_id,
            )
        except LookupError as exc:
            code = str(exc) or "BYTE_ALIAS_NOT_CONFIGURED"
            return _google_error(
                code,
                404 if code in {"BYTE_MODEL_DISABLED", "BYTE_MODEL_NOT_FOUND"} else 503,
            )
        except ValueError as exc:
            code = str(exc) or "BYTE_BAD_REQUEST"
            status_code = _BYTE_ERROR_STATUS.get(code, 400)
            return _google_error(
                code,
                status_code,
                message="internal error" if status_code >= 500 else code,
            )
        if metrics.get("status") == "error":
            return _chat_error_response(metrics, google=True)
        native_response = metrics.get("native_response")
        if isinstance(native_response, dict):
            return native_response
        return _generate_object(content, metrics)

    @app.post("/v1beta/models/{model}:generateContent", response_model=None)
    async def native_generate_content(
        model: str,
        payload: dict[str, Any],
        http_request: Request,
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | StreamingResponse | Response:
        return await run_native_generate(
            model=model,
            payload=payload,
            http_request=http_request,
            session=session,
            api_key=api_key,
            stream=False,
        )

    @app.post("/v1beta/models/{model}:streamGenerateContent", response_model=None)
    async def native_stream_generate_content(
        model: str,
        payload: dict[str, Any],
        http_request: Request,
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | StreamingResponse | Response:
        return await run_native_generate(
            model=model,
            payload=payload,
            http_request=http_request,
            session=session,
            api_key=api_key,
            stream=True,
        )

    @app.post("/v1/embeddings", response_model=None)
    async def compatible_embeddings(
        payload: dict[str, Any],
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | JSONResponse:
        """OpenAI-compatible, model-scoped embeddings with gated exact deduplication."""
        from byte_embedding_cache import cached_embedding, record_embedding

        from .native_adapters import ByteNativeError
        from .native_adapters import embed_result as native_embed_result

        model_alias = await _key_model_alias(session, api_key)
        requested_model = str(payload.get("model") or "auto")
        if requested_model not in {"auto", model_alias}:
            return _openai_error("BYTE_MODEL_SCOPE_MISMATCH", 400, message="the requested model is outside this key's scope")
        alias, endpoint = await resolve_alias(session, model_alias, org_id=api_key.org_id)
        model = decrypt_text(alias.model_cipher)
        texts = _embeddings_input_texts(payload.get("input"))
        if not texts:
            return _openai_error("BYTE_EMBEDDINGS_INPUT_REQUIRED", 400, message="input is required")
        if len(texts) > settings.embeddings_max_batch:
            return _openai_error("BYTE_EMBEDDINGS_BATCH_TOO_LARGE", 400, message=f"input exceeds the {settings.embeddings_max_batch}-item embeddings batch limit")
        requested_dims = payload.get("dimensions")
        requested_dims = int(requested_dims) if isinstance(requested_dims, int) and requested_dims > 0 else None
        encoding_format = "base64" if str(payload.get("encoding_format") or "float").lower() == "base64" else "float"

        endpoint_url = decrypt_text(endpoint.endpoint_cipher)
        connection = {
            "base_url": endpoint_url.rstrip("/"),
            "secret_key": decrypt_text(endpoint.secret_cipher),
            "adapter_profile": endpoint.adapter_profile or "byte_compatible",
        }
        adapter = str(connection["adapter_profile"])
        endpoint_capable = adapter in _EMBEDDINGS_CAPABLE_ADAPTERS or any(marker in endpoint_url.lower() for marker in _EMBEDDINGS_HOST_MARKERS)
        if endpoint_capable:
            direct_payload = {
                "endpoint_url": endpoint_url,
                "secret_key": connection["secret_key"],
                "adapter_profile": adapter,
                "model_ref": model,
                "input": list(texts),
                "dimensions": requested_dims,
                "encoding_format": encoding_format,
            }
            direct_snapshot = capture_direct_payload(direct_payload, api_surface="embeddings")
            dimensions = embedding_gate_dimensions(
                payload=direct_payload,
                model_alias=model_alias,
                harness=api_key.harness or "legacy",
                vector_dimensions=requested_dims,
                encoding_format=encoding_format,
            )
            planning_started = time.perf_counter()
            active = await active_methods_for_cell(session, api_key.org_id, dimensions)
            gate = active.get("byte_asset_ledger")
            unique_texts, expansion, dedup_metrics = deduplicate_embedding_inputs(texts)
            method_enabled = gate is not None
            provider = _embeddings_provider_label(str(connection.get("base_url") or ""), str(connection.get("adapter_profile") or ""))
            cache_model = f"embed:{direct_snapshot['endpoint_identity']}"
            selected_texts = unique_texts if method_enabled else list(texts)
            selected_expansion = expansion if method_enabled else list(range(len(texts)))
            vectors: list[list[float] | None] = [None] * len(selected_texts)
            pending_idx: list[int] = []
            pending_text: list[str] = []
            cache_items_served = 0
            for i, text_value in enumerate(selected_texts):
                hit = cached_embedding(text_value, model=cache_model, provider=provider) if method_enabled and text_value else None
                if hit is not None:
                    vectors[i] = hit
                    cache_items_served += 1
                else:
                    pending_idx.append(i)
                    pending_text.append(text_value)
            preflight_ms = (time.perf_counter() - planning_started) * 1000.0
            preflight_budget = float(gate.budget_ms) if gate is not None else 0.0
            if method_enabled and preflight_ms > preflight_budget:
                await demote_method_activations(
                    session,
                    org_id=api_key.org_id,
                    dimensions=dimensions,
                    activations={"byte_asset_ledger": gate},
                    reason="planning_latency_failure",
                )
                method_enabled = False
                selected_texts = list(texts)
                selected_expansion = list(range(len(texts)))
                vectors = [None] * len(selected_texts)
                pending_idx = list(range(len(selected_texts)))
                pending_text = list(selected_texts)
                cache_items_served = 0
            provider_usage: dict[str, Any] = {}
            if pending_text:
                try:
                    result = await native_embed_result(
                        connection,
                        model,
                        pending_text,
                        timeout_seconds=settings.request_timeout_seconds,
                        dimensions=requested_dims,
                    )
                    computed = result.vectors
                    provider_usage = dict(result.usage)
                except ByteNativeError as exc:
                    status_code = _status_for_byte_error(exc.code, exc.status)
                    message = f"{exc.code}: {exc.provider_message}" if exc.provider_message else exc.code
                    return _openai_error(exc.code, status_code, message=message, upstream_status=exc.status)
                except Exception:
                    return _openai_error("BYTE_EMBEDDINGS_PROVIDER_FAILED", 502, message="embeddings provider call failed")
                for slot, vec in zip(pending_idx, computed, strict=False):
                    vectors[slot] = vec
                    text_value = selected_texts[slot]
                    if text_value and vec:
                        persist_task = asyncio.create_task(
                            asyncio.to_thread(
                                record_embedding,
                                text_value,
                                vec,
                                model=cache_model,
                                provider=provider,
                            )
                        )
                        persist_tasks = getattr(app.state, "embedding_persist_tasks", set())
                        persist_tasks.add(persist_task)
                        persist_task.add_done_callback(persist_tasks.discard)
                        app.state.embedding_persist_tasks = persist_tasks
            unique_vectors = [vec or [] for vec in vectors]
            restored_vectors = restore_embedding_order(unique_vectors, selected_expansion)
            data = [
                {
                    "object": "embedding",
                    "embedding": _encode_embedding(vec, encoding_format),
                    "index": i,
                }
                for i, vec in enumerate(restored_vectors)
            ]
            provider_input_tokens = usage_count(provider_usage, "prompt_tokens", "input_tokens", "tokens_in")
            usage_present = any(key in provider_usage for key in ("prompt_tokens", "input_tokens", "tokens_in"))
            trust = validate_provider_usage(
                provider_input_tokens if usage_present else None,
                0 if usage_present else None,
                {"input": pending_text},
                provider_call_skipped=not pending_text,
            )
            applied = bool(method_enabled and (int(dedup_metrics["duplicate_items_removed"]) > 0 or cache_items_served > 0))
            elapsed_ms = int((time.perf_counter() - planning_started) * 1000.0)
            record = await _record_embeddings_usage(
                session,
                org_id=api_key.org_id,
                api_key=api_key,
                alias=alias,
                provider_input_tokens=provider_input_tokens,
                usage_state=trust.state,
                latency_ms=elapsed_ms,
                endpoint_identity_value=str(direct_snapshot["endpoint_identity"]),
                payload_hash_value=str(direct_snapshot["payload_hash"]),
                certification_id=gate.certification_id if gate else "",
                applied=applied,
                duplicate_items_removed=int(dedup_metrics["duplicate_items_removed"]) if method_enabled else 0,
                asset_items_total=len(texts),
                cache_items_served=cache_items_served,
            )
            return {
                "object": "list",
                "data": data,
                "model": model_alias,
                "usage": {
                    "prompt_tokens": provider_input_tokens if trust.state == "trusted" else 0,
                    "total_tokens": provider_input_tokens if trust.state == "trusted" else 0,
                },
                "byte": {
                    "request_id": record["request_id"],
                    "method_ids": ["byte_asset_ledger"] if applied else [],
                    "usage_state": trust.state,
                    "duplicate_items_removed": int(dedup_metrics["duplicate_items_removed"]) if method_enabled else 0,
                    "cache_items_served": cache_items_served,
                    "measurement_basis": record["measurement_basis"],
                    "savings_usd": record["savings_usd"],
                },
            }

        return _openai_error("BYTE_EMBEDDINGS_UNSUPPORTED", 400, message="the model scoped to this key does not support embeddings")

    @app.get("/api/v1/requests", response_model=None)
    async def list_requests(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
        page: int | None = None,
        limit: int = 50,
        status: str = "all",
        cache_hit: str = "all",
        model: str = "all",
    ) -> list[RequestOut] | dict[str, Any]:
        query = select(ByteRequest)
        if current:
            query = query.where(ByteRequest.org_id == current.org_id)
        # Internal compare probes (is_comparison rows) never belong in the customer-facing recent
        # feed; filter them out by default so the list matches the dashboard's request count.
        query = query.where(ByteRequest.is_comparison.is_(False))
        result = await session.execute(query.order_by(ByteRequest.id.desc()))
        rows = list(result.scalars())
        if status != "all":
            expected = "ok" if status == "success" else status
            rows = [row for row in rows if row.status == expected]
        if cache_hit != "all":
            want_hit = cache_hit == "true"
            rows = [row for row in rows if bool(row.provider_call_skipped) == want_hit]
        if model != "all":
            rows = [row for row in rows if row.alias == model or row.selected_alias == model]
        if page is None:
            return [request_out(item) for item in rows[: max(1, min(int(limit or 50), 500))]]
        start = max(0, (page - 1) * limit)
        selected = rows[start : start + limit]

        def request_list_row(item: ByteRequest) -> dict[str, Any]:
            row = request_out(item).model_dump()
            status_value = "success" if item.status == "ok" else item.status
            raw_cost = item.raw_cost_usd or item.cost_usd
            return {
                **row,
                "status": status_value,
                "received_at": serialize_dt(item.created_at),
                "total_latency_ms": item.latency_ms,
                "model": item.selected_alias or item.alias,
                "cache_hit": bool(item.provider_call_skipped),
                "cache_hit_type": "exact" if item.provider_call_skipped else None,
                "savings_pct": (item.savings_usd / raw_cost * 100.0) if raw_cost else 0.0,
                "measurement_basis": item.measurement_basis,
                "endpoint_identity_match": item.endpoint_identity_match,
            }

        return {
            "total": len(rows),
            "page": page,
            "limit": limit,
            "requests": [request_list_row(item) for item in selected],
        }

    @app.get("/api/v1/metrics/summary")
    async def summary(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await metrics_summary(session, org_id=getattr(current, "org_id", None))

    # --- Wave 3: billing (plans / subscriptions / seats / revenue / invoice) + Razorpay webhook --------
    # Plan-management endpoints are gated on the billing RBAC role (owner/admin/billing). The CHARGING side
    # stays inert until BYTE_BILLING_ENABLED=1 + Razorpay keys are present; the calc/record/proof + the
    # revenue rollup are always-on.

    def _plan_public(plan: BytePlan) -> dict[str, Any]:
        return {
            "id": plan.id,
            "slug": plan.slug,
            "name": plan.name,
            "platform_fee_micro_usd": int(plan.platform_fee_micro_usd or 0),
            "included_bcu_micro": int(plan.included_bcu_micro or 0),
            "overage_rate_micro_usd": int(plan.overage_rate_micro_usd or 0),
            "seats": int(plan.seats or 0),
            "provider_mode": plan.provider_mode,
            "bcu_tier": plan.bcu_tier,
            "currency": plan.currency,
            "status": plan.status,
        }

    def _subscription_public(sub: ByteSubscription | None) -> dict[str, Any]:
        if sub is None:
            return {}
        return {
            "id": sub.id,
            "org_id": sub.org_id,
            "plan_id": sub.plan_id,
            "status": sub.status,
            "seats_purchased": int(sub.seats_purchased or 0),
            "committed_bcu_micro": int(sub.committed_bcu_micro or 0),
            "invoice_currency": sub.invoice_currency,
            "fx_usd_to_currency_micro": int(sub.fx_usd_to_currency_micro or 0),
            "razorpay_customer_id": sub.razorpay_customer_id,
            "razorpay_subscription_id": sub.razorpay_subscription_id,
        }

    @app.get("/api/v1/billing/plans")
    async def list_billing_plans(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        rows = list((await session.execute(select(BytePlan).where(BytePlan.status == "active").order_by(BytePlan.id))).scalars())
        return {"plans": [_plan_public(plan) for plan in rows]}

    @app.post("/api/v1/billing/plans")
    async def create_billing_plan(
        payload: dict[str, Any] = Body(default_factory=dict),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        slug = str(payload.get("slug") or "").strip()
        if not slug:
            raise HTTPException(status_code=400, detail="BYTE_PLAN_SLUG_REQUIRED")
        plan = await upsert_plan(
            session,
            slug=slug,
            name=str(payload.get("name") or slug),
            platform_fee_micro_usd=int(payload.get("platform_fee_micro_usd") or 0),
            included_bcu_micro=int(payload.get("included_bcu_micro") or 0),
            overage_rate_micro_usd=int(payload.get("overage_rate_micro_usd") or 10_000),
            seats=int(payload.get("seats") or 1),
            provider_mode=str(payload.get("provider_mode") or "byok"),
            bcu_tier=str(payload.get("bcu_tier") or "list"),
            monthly_value_share_cap_micro_usd=int(payload.get("monthly_value_share_cap_micro_usd") or 0),
            currency=str(payload.get("currency") or get_settings().billing_currency_default),
        )
        await session.commit()
        return _plan_public(plan)

    @app.get("/api/v1/billing/subscription")
    async def get_billing_subscription(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        sub = await get_subscription(session, current.org_id)
        return {"subscription": _subscription_public(sub)}

    @app.post("/api/v1/billing/subscribe")
    async def subscribe_billing(
        payload: dict[str, Any] = Body(default_factory=dict),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        plan_slug = str(payload.get("plan_slug") or "").strip()
        if not plan_slug:
            raise HTTPException(status_code=400, detail="BYTE_PLAN_SLUG_REQUIRED")
        try:
            sub = await subscribe_org(
                session,
                org_id=current.org_id,
                plan_slug=plan_slug,
                seats_purchased=int(payload.get("seats_purchased") or 0),
                invoice_currency=str(payload.get("invoice_currency") or ""),
                fx_rate=payload.get("fx_rate"),
            )
        except ValueError as exc:
            code = str(exc) or "BYTE_SUBSCRIBE_FAILED"
            raise HTTPException(status_code=404 if code in {"BYTE_PLAN_NOT_FOUND", "BYTE_ORG_NOT_FOUND"} else 400, detail=code) from exc
        await session.commit()
        return {"subscription": _subscription_public(sub)}

    @app.post("/api/v1/billing/seats")
    async def assign_billing_seat(
        payload: dict[str, Any] = Body(default_factory=dict),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        principal = str(payload.get("principal_id") or "").strip()
        if not principal:
            raise HTTPException(status_code=400, detail="BYTE_SEAT_PRINCIPAL_REQUIRED")
        try:
            seat = await assign_seat(session, org_id=current.org_id, principal_id=principal)
        except ValueError as exc:
            code = str(exc) or "BYTE_SEAT_FAILED"
            # Seat/quota breach -> 429 (quota exceeded), other validation -> 400.
            raise HTTPException(status_code=429 if code == "BYTE_SEAT_QUOTA_EXCEEDED" else 400, detail=code) from exc
        await session.commit()
        return {"seat_id": seat.id, "principal_id": seat.principal_id, "status": seat.status}

    @app.get("/api/v1/billing/revenue")
    async def billing_revenue(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        return await revenue_rollup(session, org_id=current.org_id)

    @app.post("/api/v1/billing/invoice/assemble")
    async def assemble_billing_invoice(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        invoice = await assemble_monthly_invoice(session, org_id=current.org_id)
        collection = await collect_invoice_via_razorpay(session, org_id=current.org_id, invoice=invoice)
        await session.commit()
        return {
            "invoice_id": invoice.id,
            "period_start": invoice.period_start.isoformat() if invoice.period_start else "",
            "customer_bill_micro_usd": int(invoice.customer_bill_micro_usd or 0),
            "platform_micro_usd": int(invoice.platform_micro_usd or 0),
            "total_minor_units": int(invoice.total_minor_units or 0),
            "invoice_currency": invoice.invoice_currency,
            "status": invoice.status,
            "sealed": bool(invoice.sealed),
            "collection": collection,
        }

    @app.get("/api/v1/billing/rate-card")
    async def billing_rate_card(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        # The published BCU rate-card (Wave 4): the per-SKU micro-BCU meter rates (rendered as whole BCUs)
        # plus the per-BCU USD tier resolved by THIS org's plan, and the pinned active rate-card snapshot
        # the org meters against. Pure publication of the rates already used to bill - no charge happens here.
        plan = await _org_plan_slug(session, current.org_id)
        rate_card = await _resolve_bcu_rate_card(session, current.org_id, plan)
        per_bcu_rate = rate_card.get("rate_usd")
        skus = {
            "gateway": byte_bcu.SKU_GATEWAY_MICRO_BCU,
            "input_per_1k": byte_bcu.SKU_INPUT_MICRO_BCU_PER_1K,
            "output_per_1k": byte_bcu.SKU_OUTPUT_MICRO_BCU_PER_1K,
            "cache_read_per_1k": byte_bcu.SKU_CACHE_READ_MICRO_BCU_PER_1K,
            "cache_write_per_1k": byte_bcu.SKU_CACHE_WRITE_MICRO_BCU_PER_1K,
            "proof_per_1k": byte_bcu.SKU_PROOF_MICRO_BCU_PER_1K,
        }
        return {
            "tier": str(rate_card.get("tier") or byte_bcu.tier_for_plan(plan)),
            "plan": plan,
            "snapshot_id": str(rate_card.get("snapshot_id") or ""),
            "per_bcu_usd": float(per_bcu_rate) if per_bcu_rate is not None else float(byte_bcu.DEFAULT_PER_BCU_RATE_USD),
            "per_bcu_usd_by_tier": {tier: float(rate) for tier, rate in byte_bcu.PER_BCU_RATE_USD.items()},
            "skus_bcu": {name: micro / 1_000_000.0 for name, micro in skus.items()},
            "skus_micro_bcu": {name: int(micro) for name, micro in skus.items()},
            "currency": "USD",
        }

    @app.get("/api/v1/billing/bill")
    async def billing_bill(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        # The CURRENT-PERIOD bill (Wave 4), assembled from OUR immutable usage ledger (the source of truth),
        # NOT read back from Razorpay. HONEST status: "accrued" until a sealed Razorpay invoice exists for the
        # period (and when billing is inert it can NEVER be anything but accrued); "invoiced" once collected.
        # Money is integer micro-USD until the USD float view; the platform fee comes from the org's plan.
        org_id = current.org_id
        period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        period_end = billing_period_end(period_start)
        pass_through_micro, bcu_micro, premium_micro, value_share_micro, customer_bill_micro = await billing_ledger_totals(
            session,
            org_id=org_id,
            period_start=period_start,
            period_end=period_end,
        )
        sub = await get_subscription(session, org_id)
        currency = (sub.invoice_currency if sub is not None else get_settings().billing_currency_default).upper()
        platform_micro = 0
        if sub is not None:
            plan_row = await session.get(BytePlan, int(sub.plan_id))
            platform_micro = int(getattr(plan_row, "platform_fee_micro_usd", 0) or 0)
        # A sealed invoice for THIS period means it has been handed to Razorpay to collect (status invoiced).
        invoice = (
            await session.execute(
                select(ByteBillingInvoice).where(
                    ByteBillingInvoice.org_id == int(org_id),
                    ByteBillingInvoice.period_start == period_start,
                )
            )
        ).scalar_one_or_none()
        invoiced = invoice is not None and bool(invoice.sealed) and bool(str(invoice.razorpay_invoice_id or ""))
        status = "invoiced" if invoiced else "accrued"

        def _usd(micro: int) -> float:
            return float(money.from_micro_usd(int(micro)))

        result: dict[str, Any] = {
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
            "pass_through_usd": _usd(pass_through_micro),
            "bcu_fee_usd": _usd(bcu_micro),
            "platform_fee_usd": _usd(platform_micro),
            "premium_usd": _usd(premium_micro),
            "value_share_usd": _usd(value_share_micro),
            "customer_bill_usd": _usd(customer_bill_micro),
            "currency": currency,
            "status": status,
            "billing_enabled": bool(billing_enabled()),
            # HONESTY note surfaced to clients: an accrued bill is a running estimate from our ledger, not a
            # finalized invoice. Razorpay only collects; it never decides what to bill.
            "is_invoice": invoiced,
        }
        if invoiced:
            result["razorpay_invoice_id"] = str(invoice.razorpay_invoice_id or "")
        return result

    @app.get("/api/v1/billing/certificate")
    async def billing_certificate(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_billing_role),
    ) -> dict[str, Any]:
        # The certificate includes only trusted, same-endpoint, quality-passing measurements.
        org_id = current.org_id
        period_start = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        period_end = billing_period_end(period_start)
        rows = list(
            (
                await session.execute(
                    select(ByteRequest).where(
                        ByteRequest.org_id == int(org_id),
                        ByteRequest.is_comparison.is_(False),
                        ByteRequest.created_at >= period_start,
                        ByteRequest.created_at < period_end,
                    )
                )
            ).scalars()
        )
        sample_values: list[float] = []
        excluded = {
            "non_billable": 0,
            "no_measurement": 0,
            "usage_untrusted": 0,
            "endpoint_mismatch": 0,
            "quality_failed": 0,
        }
        for row in rows:
            if not row.billable:
                excluded["non_billable"] += 1
                continue
            if row.measurement_basis not in {
                "provider_counted_counterfactual",
                "provider_usage_delta",
                "cache_skipped",
                "paired_certified",
                "external_billing_reconciled",
            }:
                excluded["no_measurement"] += 1
                continue
            if row.usage_source == "usage_untrusted":
                excluded["usage_untrusted"] += 1
                continue
            if not row.endpoint_identity_match:
                excluded["endpoint_mismatch"] += 1
                continue
            if row.quality_result != "passed":
                excluded["quality_failed"] += 1
                continue
            sample_values.append(float(row.savings_usd or 0.0))
        mean, lo, hi, half_width = byte_prove.mean_ci95(sample_values)

        def _finite(value: float) -> float | None:
            # inf/-inf (n<2, no statistical power) is not JSON-representable; surface null, an honest signal.
            return value if isinstance(value, float) and value not in (float("inf"), float("-inf")) else None

        payload = {
            "org_id": int(org_id),
            "period_start": period_start.isoformat(),
            "period_end": period_end.isoformat(),
            "sample_size": len(sample_values),
            "savings_mean_usd": float(mean),
            "savings_ci95_low_usd": _finite(lo),
            "savings_ci95_high_usd": _finite(hi),
            "savings_ci95_half_width_usd": _finite(half_width),
            "quality_floor": "no_regression",
            "min_evidence_n": MIN_GATE_SAMPLES,
            "excluded_traffic": excluded,
        }
        envelope = byte_attest.sign_for_org(
            org_id,
            payload,
            schema_version="byte.savings.certificate.v1",
            signed_at=datetime.now(UTC).isoformat(),
        )
        return {
            "period": {"start": period_start.isoformat(), "end": period_end.isoformat()},
            "sample_size": len(sample_values),
            "savings_ci95": {
                "mean_usd": float(mean),
                "low_usd": _finite(lo),
                "high_usd": _finite(hi),
                "half_width_usd": _finite(half_width),
            },
            "quality_floor": "no_regression",
            "excluded_traffic": excluded,
            "org_fingerprint": byte_attest.key_fingerprint_for_org(org_id),
            "signed_envelope": envelope,
        }

    @app.post("/api/v1/billing/webhooks/razorpay")
    async def razorpay_webhook(request: Request, session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        # Read the RAW body for the HMAC verification - re-serializing parsed JSON would change the bytes
        # and break the signature. The handler verifies X-Razorpay-Signature + de-dups on the event id;
        # an invalid signature is 400, a duplicate is acknowledged (200) without re-applying.
        raw_body = await request.body()
        signature = request.headers.get("X-Razorpay-Signature") or request.headers.get("x-razorpay-signature") or ""
        try:
            result = await handle_razorpay_webhook(session, raw_body=raw_body, signature=signature)
        except ValueError as exc:
            await session.rollback()
            code = str(exc) or "BYTE_WEBHOOK_FAILED"
            raise HTTPException(status_code=400, detail=code) from exc
        await session.commit()
        return result

    register_exact_routes(app)
    register_enterprise_routes(app)
    register_product_routes(app)

    register_attachment_routes(app, require_api_key)
    register_media_routes(app)
    return app


app = create_app()
