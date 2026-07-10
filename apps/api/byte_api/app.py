from __future__ import annotations

import contextlib
import json
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from byte_router import ROUTER_KIND_LABELS, router_runtime_status
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException as StarletteHTTPException

from byte_api.byte_utils import billing_period_end, native_kv_tier

from . import byte_attest, byte_bcu, byte_prove, byte_recorder, byte_run_diff, money
from .attachments import AttachmentNotReady, register_attachment_routes
from .auth import CurrentUser, optional_user, require_billing_role, require_user_or_dev
from .byte_billing import billing_enabled
from .config import get_settings
from .crypto import decrypt_text
from .db import SessionLocal, get_session, init_db
from .media_routes import register_media_routes
from .models import (
    ByteAlias,
    ByteBillingInvoice,
    ByteCalibrationRun,
    ByteClientKey,
    ByteCompressorProfile,
    ByteEndpoint,
    ByteEngineProfile,
    ByteEvaluationRun,
    ByteKVCacheEvent,
    ByteKVCachePolicy,
    ByteModelConnection,
    BytePlan,
    ByteRequest,
    ByteRouterProfile,
    ByteSubscription,
    ByteUsageLedger,
    ByteWorkflowRun,
)
from .product import register_product_routes
from .schemas import (
    AliasCreate,
    AliasOut,
    CalibrationCreate,
    CalibrationOut,
    ChatCompleteOut,
    ChatRequest,
    CompressorPreviewCreate,
    CompressorPreviewOut,
    CompressorProfileCreate,
    CompressorProfileOut,
    EndpointCreate,
    EndpointOut,
    EngineLaunchPlanOut,
    EngineProfileCreate,
    EngineProfileOut,
    EngineRunOut,
    EvaluationCreate,
    EvaluationOut,
    KeyCreate,
    KeyCreateOut,
    KeyOut,
    KeyRotate,
    KVCacheEventOut,
    KVCachePlanCreate,
    KVCachePlanOut,
    KVCachePolicyCreate,
    KVCachePolicyOut,
    OptimizationOverrides,
    RequestOut,
    RouterDecisionOut,
    RouterDecisionRequest,
    RouterProfileCreate,
    RouterProfileOut,
    WorkflowRunOut,
)
from .security import configure_security
from .services import (
    _org_plan_slug,
    _org_provider_mode,
    _record_fields_for_columns,
    _resolve_bcu_rate_card,
    anthropic_to_chat_request,
    approx_tokens,
    assemble_monthly_invoice,
    assign_seat,
    brand_scan_summary,
    build_workload_plan,
    collect_invoice_via_razorpay,
    compressor_health,
    create_alias,
    create_client_key,
    create_compressor_profile,
    create_endpoint,
    create_engine_profile,
    create_kv_cache_policy,
    create_router_profile,
    decide_route,
    enforce_usage_quota,
    engine_profile_launch_plan,
    engine_profile_public,
    engine_runtime_status,
    ensure_default_compressor_profile,
    ensure_default_engine_profile,
    ensure_engine_alias,
    ensure_org,
    execute_chat,
    execute_chat_stream,
    execute_kv_cache_plan,
    execute_messages_stream,
    execute_workload_plan,
    get_subscription,
    handle_razorpay_webhook,
    idempotency_fingerprint,
    idempotency_lookup,
    idempotency_store,
    kv_cache_health,
    list_calibration_runs,
    list_compressor_profiles,
    list_engine_profiles,
    list_evaluation_runs,
    list_kv_cache_events,
    list_kv_cache_policies,
    list_router_profiles,
    list_workflow_runs,
    maybe_run_agentic,
    metrics_summary,
    poll_chat_batch,
    record_usage_ledger,
    resolve_client_key,
    retrain_learned_models,
    revenue_rollup,
    rotate_client_key,
    run_calibration,
    run_evaluation,
    serialize_dt,
    sidecar_health,
    start_engine_profile,
    start_engine_runtime,
    start_engine_runtime_if_configured,
    start_sidecar_if_needed,
    stop_engine_profile,
    stop_engine_runtime,
    stop_sidecar,
    submit_chat_as_batch,
    subscribe_org,
    train_global_models,
    train_reranker_model,
    train_router_model,
    upsert_plan,
    verify_workload_plan,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    async with SessionLocal() as session:
        await ensure_engine_alias(session)
        await ensure_default_engine_profile(session)
        await ensure_default_compressor_profile(session)
        await start_engine_runtime_if_configured(session)
    async with SessionLocal() as session:
        from .media_bootstrap import apply_overrides_from_env
        await apply_overrides_from_env(session)
    await start_sidecar_if_needed()
    # Train the global default learned optimizers from the offline synthetic dataset (prod, env-gated,
    # once-if-absent). Backgrounded so it never delays readiness; no-op unless enabled.
    import asyncio as _asyncio

    from .services import autotrain_global_optimizers_if_enabled
    app.state.autotrain_task = _asyncio.create_task(autotrain_global_optimizers_if_enabled())
    # Bind the persistent embedding L2 and warm-start the in-process L1 from the hottest rows. Env-gated
    # (BYTE_EMBED_CACHE_PERSIST) and backgrounded so it never delays readiness; with persist off it is a
    # clean no-op and the embedding cache stays the pure in-process LRU.
    from byte_embedding_cache.store import install_store_and_warm
    app.state.embed_l2_task = _asyncio.create_task(install_store_and_warm())
    yield
    await stop_sidecar()
    async with SessionLocal() as session:
        await stop_engine_runtime(session)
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


async def engine_profile_out(item: ByteEngineProfile) -> EngineProfileOut:
    return EngineProfileOut(**await engine_profile_public(item))


def key_out(item: ByteClientKey) -> KeyOut:
    return KeyOut(
        id=item.id,
        name=item.name,
        key_prefix=item.key_prefix,
        preset=item.preset,
        active=item.active,
        last_used_at=serialize_dt(item.last_used_at) if item.last_used_at else None,
        expires_at=serialize_dt(item.expires_at) if item.expires_at else None,
        created_at=serialize_dt(item.created_at),
    )


# Byte error code -> HTTP status for the gateway (/v1/*) surface. Anything not listed
# is treated as a provider/upstream failure (502 Bad Gateway). This lets the
# OpenAI/Anthropic-compatible non-streaming endpoints return a correct non-200 instead
# of a 200 carrying a placeholder body, so clients (and the Byte CLI) reliably detect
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
    "BYTE_NATIVE_ROUTE_UNAVAILABLE": 404,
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
    is kept alongside so first-party callers that read it (the Byte CLI, existing tooling)
    keep working unchanged."""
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


def _chat_error_response(metrics: dict[str, Any], *, anthropic: bool = False) -> JSONResponse:
    """Build the gateway error envelope for a non-streaming chat result whose
    ``metrics["status"] == "error"``. Maps the Byte/upstream code to an HTTP status and
    surfaces the provider's reason so the failure is both detectable and explainable."""
    code = str(metrics.get("error_code") or "BYTE_NATIVE_REQUEST_FAILED")
    detail = str(metrics.get("error_detail") or "").strip()
    upstream_status = int(metrics.get("error_status") or 0)
    status_code = _status_for_byte_error(code, upstream_status)
    message = f"{code}: {detail}" if detail else code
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
    if code == "BYTE_ROUTER_PROFILE_NOT_FOUND":
        # A router selector naming an unknown profile is a permanent 404, not a transient 503:
        # a 503 invites client retries on a misconfiguration that will never resolve.
        message = "the requested router profile does not exist"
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
    """Single non-streaming entry for every OpenAI-chat-shaped surface (chat/completions,
    completions, responses, messages). Enforces quota, then runs the agentic loop whenever the
    request carries tools (so tool/episode rollup + tool-cache fire on ANY harness tool turn, not
    only when org MCP is present), else the plain passthrough. maybe_run_agentic returns None to
    fall through, keeping the no-tools path byte-identical to before."""
    await enforce_usage_quota(session, org_id)
    if request.tools:
        agentic = await maybe_run_agentic(session, request, surface, org_id)
        if agentic is not None:
            return agentic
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
    usage: dict[str, Any] = {"prompt_tokens": metrics.get("tokens_in", 0), "completion_tokens": metrics.get("tokens_out", 0), "total_tokens": int(metrics.get("tokens_in", 0) or 0) + int(metrics.get("tokens_out", 0) or 0)}
    if finish_reason == "length":
        usage["byte_truncated"] = True
    yield _chunk({}, finish_reason, usage=usage)
    yield b"data: [DONE]\n\n"


async def _stream_chat_response(session: AsyncSession, request: ChatRequest, surface: str, org_id: int) -> StreamingResponse:
    """Streaming entry for the OpenAI-chat-shaped surfaces. When tools are present, run the agentic
    loop FIRST; if it returns, re-emit its final answer as a single OpenAI SSE stream so the harness
    still consumes a stream. Otherwise (no tools / agentic falls through) stream execute_chat_stream
    unchanged -- never-worse on the common non-agentic token path."""
    await enforce_usage_quota(session, org_id)
    if request.tools:
        agentic = await maybe_run_agentic(session, request, surface, org_id)
        if agentic is not None:
            content, metrics = agentic
            return StreamingResponse(_sse_from_agentic_openai(content, metrics, request.model), media_type="text/event-stream")
    return StreamingResponse(execute_chat_stream(session, request, surface, org_id=org_id), media_type="text/event-stream")


async def _sse_from_agentic_anthropic(content: str, metrics: dict[str, Any], model: str) -> AsyncIterator[bytes]:
    """Minimal Anthropic Messages SSE re-emitter for a precomputed agentic result. Mirrors
    execute_messages_stream's framing (message_start -> a text block -> tool_use blocks ->
    message_delta -> message_stop) emitting the final content in one delta."""
    message_id = f"msg_{_opaque_request_token(metrics.get('request_id'))}"
    resolved = _resolved_model_echo(metrics, model)

    def sse(event: str, data: dict[str, Any]) -> bytes:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    yield sse("message_start", {"type": "message_start", "message": {"id": message_id, "type": "message", "role": "assistant", "model": resolved, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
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
        yield sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": str(call.get("id") or ""), "name": str(fn.get("name") or ""), "input": {}}})
        yield sse("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": json.dumps(arguments)}})
        yield sse("content_block_stop", {"type": "content_block_stop", "index": index})
        index += 1
    stop_reason = _normalize_stop_reason_anthropic(metrics, tool_calls)
    yield sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"input_tokens": metrics.get("tokens_in", 0), "output_tokens": metrics.get("tokens_out", 0)}})
    yield sse("message_stop", {"type": "message_stop"})


async def _stream_messages_response(session: AsyncSession, request: ChatRequest, org_id: int) -> StreamingResponse:
    """Anthropic Messages streaming entry. Agentic-first when tools are present (re-emit the final
    answer as Anthropic SSE); otherwise stream execute_messages_stream unchanged."""
    await enforce_usage_quota(session, org_id)
    if request.tools:
        agentic = await maybe_run_agentic(session, request, "byte_messages_compat", org_id)
        if agentic is not None:
            content, metrics = agentic
            return StreamingResponse(_sse_from_agentic_anthropic(content, metrics, request.model), media_type="text/event-stream")
    return StreamingResponse(execute_messages_stream(session, request, org_id=org_id), media_type="text/event-stream")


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
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": str(item.get("call_id") or item.get("id") or ""),
                        "type": "function",
                        "function": {"name": str(item.get("name") or ""), "arguments": args if isinstance(args, str) else json.dumps(args or {})},
                    }],
                })
                continue
            if itype == "function_call_output":
                messages.append({
                    "role": "tool",
                    "content": _responses_text_parts(item.get("output")),
                    "tool_call_id": str(item.get("call_id") or item.get("id") or ""),
                })
                continue
            role = str(item.get("role") or "user")
            content = _responses_content_parts(item.get("content"))
            if content:
                messages.append({"role": role, "content": content})
    if not any(m.get("role") in ("user", "tool") for m in messages):
        raise ValueError("BYTE_RESPONSES_EMPTY")
    stop = payload.get("stop")
    metadata = payload.get("metadata")
    tools = payload.get("tools")
    return ChatRequest(
        model=str(payload.get("model") or "byte-default"),
        messages=messages,
        temperature=payload.get("temperature"),
        top_p=payload.get("top_p"),
        max_tokens=payload.get("max_output_tokens") if payload.get("max_output_tokens") is not None else payload.get("max_tokens"),
        stop=stop if isinstance(stop, str | list) else None,
        # Responses function tools are function-compatible enough to pass through; services normalizes.
        tools=tools if isinstance(tools, list) else None,
        tool_choice=payload.get("tool_choice"),
        metadata=metadata if isinstance(metadata, dict) else {},
        stream=bool(payload.get("stream")),
    )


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
    """BV-053: request-body validation on a gateway (/v1/*) route returns the OpenAI/Anthropic
    error envelope (error{message,type:invalid_request_error,code,param}) at HTTP 400 -- not
    FastAPI's default 422 {detail:[...]} array, which OpenAI-compatible clients cannot parse and
    which uses the wrong status. Control-plane (/api/*) routes keep FastAPI's default 422 so
    first-party tooling and the existing API contract are unchanged."""
    path = request.url.path
    if not path.startswith("/v1/"):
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


def _apply_key_profile(payload: ChatRequest, key: ByteClientKey, request: Request | None = None) -> None:
    """Apply a Byte key's stored optimization profile when the caller sent none.

    Precedence: an explicit per-request optimization_overrides wins; otherwise the
    key's profile applies; otherwise the org default. This lets env-only harnesses
    (Claude Code, Codex, Cursor) get a per-integration profile via their key.
    """
    data: dict[str, Any] = {}
    raw = getattr(key, "optimization_overrides_json", "") or ""
    if raw:
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    key_preset = str(getattr(key, "preset", None) or "")
    if key_preset and not data.get("preset"):
        data["preset"] = key_preset
    raw_scope = data.get("scope") if isinstance(data.get("scope"), dict) else {}
    scope = {
        field: str(raw_scope.get(field) or "")[:160]
        for field in ("tool", "workspace", "session", "model")
        if raw_scope.get(field)
    }
    integration = str(scope.get("tool") or _client_integration(request))[:80]
    metadata = dict(payload.metadata or {})
    metadata["_byte_client"] = {
        "key_id": int(getattr(key, "id", 0) or 0),
        "key_name": str(getattr(key, "name", "") or "")[:160],
        "key_prefix": str(getattr(key, "key_prefix", "") or "")[:32],
        "key_preset": key_preset,
        "integration": integration,
        "scope": scope,
    }
    payload.metadata = metadata
    if payload.optimization_overrides is not None:
        return
    if data:
        try:
            payload.optimization_overrides = OptimizationOverrides(**data)
        except Exception:
            payload.optimization_overrides = None


def _json_value(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw or "")
    except Exception:
        return fallback


class RequestOutBilled(RequestOut):
    """``RequestOut`` plus the Wave 4 per-request BCU/billing + confidence-proof fields.

    Subclassed in app.py (which owns the serializer) rather than threaded through ``schemas.py`` so
    the additive contract stays local to the producer. Every field is additive with a default 0/""
    (the BACKWARD-COMPAT rule: the savings_usd family on ``RequestOut`` is never removed/repurposed;
    these only ADD the revenue/confidence view). ``bcu_total`` is whole BCUs (float); the ``*_usd``
    fields are USD floats derived ONCE from the integer micro-USD columns; ``effective_price_per_mtok``
    is ``customer_bill_usd / ((tokens_in+tokens_out)/1e6)`` and 0 when the request moved no tokens.
    """

    bcu_total: float = 0.0
    bcu_fee_usd: float = 0.0
    customer_bill_usd: float = 0.0
    byte_supplier_cost_usd: float = 0.0
    pass_through_usd: float = 0.0
    premium_usd: float = 0.0
    value_share_usd: float = 0.0
    confidence_score: float = 0.0
    confidence_state: str = "estimated"
    savings_status: str = "estimated"
    baseline_policy_version: int = 0
    invoice_currency: str = ""
    effective_price_per_mtok: float = 0.0
    client_integration: str = ""
    client_key_id: int = 0
    client_key_name: str = ""
    client_key_prefix: str = ""
    client_key_preset: str = ""
    optimization_preset: str = ""
    client_scope: dict[str, Any] = Field(default_factory=dict)


def _request_billing_fields(item: ByteRequest) -> dict[str, Any]:
    """Compute the Wave 4 additive per-request billing + confidence fields for the serializer.

    Reads the integer micro-USD / micro-BCU columns (Wave 2/3) and renders the USD/BCU float view
    the contract specifies. ``effective_price_per_mtok`` guards tokens==0 -> 0.0 (no divide), so a
    cached/zero-token request reports 0 rather than infinity. All reads default to 0/"" so a row
    written before these columns existed serializes cleanly."""
    customer_bill_usd = float(money.from_micro_usd(int(getattr(item, "customer_bill_micro_usd", 0) or 0)))
    total_tokens = int(getattr(item, "tokens_in", 0) or 0) + int(getattr(item, "tokens_out", 0) or 0)
    eff_price = (customer_bill_usd / (total_tokens / 1_000_000.0)) if total_tokens > 0 else 0.0
    return {
        "bcu_total": float(int(getattr(item, "bcu_total_micro", 0) or 0)) / 1_000_000.0,
        "bcu_fee_usd": float(money.from_micro_usd(int(getattr(item, "bcu_fee_micro_usd", 0) or 0))),
        "customer_bill_usd": customer_bill_usd,
        "byte_supplier_cost_usd": float(money.from_micro_usd(int(getattr(item, "byte_supplier_cost_micro_usd", 0) or 0))),
        "pass_through_usd": float(money.from_micro_usd(int(getattr(item, "pass_through_micro_usd", 0) or 0))),
        "premium_usd": float(money.from_micro_usd(int(getattr(item, "premium_micro_usd", 0) or 0))),
        "value_share_usd": float(money.from_micro_usd(int(getattr(item, "value_share_micro_usd", 0) or 0))),
        "confidence_score": float(getattr(item, "confidence_score", 0.0) or 0.0),
        "confidence_state": str(getattr(item, "confidence_state", "") or "estimated"),
        "savings_status": str(getattr(item, "savings_status", "") or "estimated"),
        "baseline_policy_version": int(getattr(item, "baseline_policy_version", 0) or 0),
        "invoice_currency": str(getattr(item, "invoice_currency", "") or ""),
        "effective_price_per_mtok": float(eff_price),
    }


def request_out(item: ByteRequest) -> RequestOutBilled:
    decision_trace = _json_value(getattr(item, "decision_trace_json", "{}"), {})
    quality_fallback = decision_trace.get("quality_fallback") if isinstance(decision_trace, dict) else {}
    quality_fallback = quality_fallback if isinstance(quality_fallback, dict) else {}
    forensics = _json_value(getattr(item, "forensics_json", "{}"), {})
    client_context = forensics.get("client") if isinstance(forensics, dict) else {}
    client_context = client_context if isinstance(client_context, dict) else {}
    client_scope = client_context.get("scope") if isinstance(client_context.get("scope"), dict) else {}
    return RequestOutBilled(
        **_request_billing_fields(item),
        client_integration=str(client_context.get("integration") or ""),
        client_key_id=int(client_context.get("key_id") or 0),
        client_key_name=str(client_context.get("key_name") or ""),
        client_key_prefix=str(client_context.get("key_prefix") or ""),
        client_key_preset=str(client_context.get("key_preset") or ""),
        optimization_preset=str(client_context.get("optimization_preset") or ""),
        client_scope=client_scope,
        id=item.id,
        surface=item.surface,
        alias=item.alias,
        status=item.status,
        latency_ms=item.latency_ms,
        tokens_in=item.tokens_in,
        tokens_out=item.tokens_out,
        cost_usd=item.cost_usd,
        raw_cost_usd=item.raw_cost_usd,
        byte_cost_usd=item.byte_cost_usd,
        savings_usd=item.savings_usd,
        routing_savings_usd=item.routing_savings_usd,
        compression_savings_usd=item.compression_savings_usd,
        cache_savings_usd=item.cache_savings_usd,
        runtime_savings_usd=item.runtime_savings_usd,
        unattributed_savings_usd=item.unattributed_savings_usd,
        single_model_savings_usd=getattr(item, "single_model_savings_usd", 0.0),
        same_model_savings_usd=getattr(item, "same_model_savings_usd", 0.0),
        multi_model_savings_usd=getattr(item, "multi_model_savings_usd", 0.0),
        method_ids=[str(value) for value in _json_value(getattr(item, "method_ids_json", "[]"), []) if str(value)],
        method_family=getattr(item, "method_family", ""),
        opportunity_state=getattr(item, "opportunity_state", ""),
        attribution=_json_value(getattr(item, "attribution_json", "{}"), {}),
        cost_reduction_pct=getattr(item, "cost_reduction_pct", 0.0),
        latency_reduction_pct=getattr(item, "latency_reduction_pct", 0.0),
        quality_gate_state=getattr(item, "quality_gate_state", ""),
        discard_reason=getattr(item, "discard_reason", ""),
        baseline_alias=item.baseline_alias,
        byte_alias=item.byte_alias,
        ttft_ms=item.ttft_ms,
        latency_saved_ms=item.latency_saved_ms,
        native_outcome_status=item.native_outcome_status,
        context_reuse_state=item.context_reuse_state,
        provider_cache_state=item.provider_cache_state,
        cached_input_tokens=item.cached_input_tokens,
        provider_cached_tokens=int(getattr(item, "provider_cached_tokens", 0) or 0),
        provider_cached_discount_usd=float(getattr(item, "provider_cached_discount_usd", 0.0) or 0.0),
        context_trimmed_tokens=int(getattr(item, "context_trimmed_tokens", 0) or 0),
        context_trim_source=str(getattr(item, "context_trim_source", "") or ""),
        price_snapshot_id=item.price_snapshot_id,
        pricing_status=item.pricing_status,
        usage_source=item.usage_source,
        input_price_per_million=item.input_price_per_million,
        output_price_per_million=item.output_price_per_million,
        billing_currency=item.billing_currency,
        route_layer=item.route_layer,
        cache_layer=item.cache_layer,
        kv_policy=item.kv_policy,
        kv_hit_tokens=item.kv_hit_tokens,
        kv_miss_tokens=item.kv_miss_tokens,
        kv_hit_rate=item.kv_hit_rate,
        kv_saved_ttft_ms=item.kv_saved_ttft_ms,
        kv_transfer_ms=item.kv_transfer_ms,
        router_profile=item.router_profile,
        router_kind=item.router_kind,
        selected_alias=item.selected_alias,
        decision_score=item.decision_score,
        threshold=item.threshold,
        compressor_profile=item.compressor_profile,
        compression_status=item.compression_status,
        original_tokens=item.original_tokens,
        compressed_tokens=item.compressed_tokens,
        compression_ratio=item.compression_ratio,
        compressor_latency_ms=item.compressor_latency_ms,
        fallback_attempts=item.fallback_attempts,
        fallback_alias=item.fallback_alias,
        fallback_reason=item.fallback_reason,
        fallback_status=item.fallback_status,
        action_router_state=getattr(item, "action_router_state", ""),
        activated_actions=[str(value) for value in _json_value(getattr(item, "activated_actions_json", "[]"), []) if isinstance(value, str)],
        skipped_actions=[value for value in _json_value(getattr(item, "skipped_actions_json", "[]"), []) if isinstance(value, dict)],
        action_router_decision=_json_value(getattr(item, "action_router_decision_json", "{}"), {}),
        shared_preflight_ms=getattr(item, "shared_preflight_ms", 0),
        routed_action_overhead_ms=getattr(item, "routed_action_overhead_ms", 0),
        fast_thought_state=getattr(item, "fast_thought_state", ""),
        long_context_policy=getattr(item, "long_context_policy", ""),
        activated_cost_delta=_json_value(getattr(item, "activated_cost_delta_json", "{}"), {}),
        provider_call_skipped=bool(getattr(item, "provider_call_skipped", False)),
        input_tokens_removed=getattr(item, "input_tokens_removed", 0),
        schema_tokens_avoided=getattr(item, "schema_tokens_avoided", 0),
        tool_contract_status=getattr(item, "tool_contract_status", ""),
        tools_before=getattr(item, "tools_before", 0),
        tools_after=getattr(item, "tools_after", 0),
        rag_budget_status=getattr(item, "rag_budget_status", ""),
        retrieval_chunks_before=getattr(item, "retrieval_chunks_before", 0),
        retrieval_chunks_after=getattr(item, "retrieval_chunks_after", 0),
        retrieval_tokens_before=getattr(item, "retrieval_tokens_before", 0),
        retrieval_tokens_after=getattr(item, "retrieval_tokens_after", 0),
        retrieval_tokens_saved=getattr(item, "retrieval_tokens_saved", 0),
        repair_cost_usd=getattr(item, "repair_cost_usd", 0.0),
        slo_class=getattr(item, "slo_class", ""),
        queue_wait_ms=getattr(item, "queue_wait_ms", 0),
        coalesced_requests=getattr(item, "coalesced_requests", 0),
        batch_job_id=getattr(item, "batch_job_id", ""),
        savings_ledger_state=getattr(item, "savings_ledger_state", ""),
        no_opportunity_reason=getattr(item, "no_opportunity_reason", ""),
        response_cache_status=getattr(item, "response_cache_status", ""),
        code_delta_status=getattr(item, "code_delta_status", ""),
        prediction_prepared_tokens=getattr(item, "prediction_prepared_tokens", 0),
        triad_state=getattr(item, "triad_state", ""),
        triad_mode=getattr(item, "triad_mode", ""),
        triad_win=bool(getattr(item, "triad_win", False)),
        triad_reason=getattr(item, "triad_reason", ""),
        accuracy_state=getattr(item, "accuracy_state", ""),
        cost_state=getattr(item, "cost_state", ""),
        latency_state=getattr(item, "latency_state", ""),
        projected_cost_delta_usd=getattr(item, "projected_cost_delta_usd", 0.0),
        projected_latency_delta_ms=getattr(item, "projected_latency_delta_ms", 0),
        projected_tokens_saved=getattr(item, "projected_tokens_saved", 0),
        actual_cost_delta_usd=getattr(item, "actual_cost_delta_usd", 0.0),
        actual_latency_delta_ms=getattr(item, "actual_latency_delta_ms", 0),
        actual_tokens_saved=getattr(item, "actual_tokens_saved", 0),
        byte_added_tokens=getattr(item, "byte_added_tokens", 0),
        reused_output_tokens=getattr(item, "reused_output_tokens", 0),
        generated_output_tokens=getattr(item, "generated_output_tokens", 0),
        repair_attempts=getattr(item, "repair_attempts", 0),
        repair_status=getattr(item, "repair_status", ""),
        work_class_hash=getattr(item, "work_class_hash", ""),
        triad_evidence=_json_value(getattr(item, "triad_evidence_json", "{}"), {}),
        single_model_governor_status=getattr(item, "single_model_governor_status", ""),
        model_capability_profile=_json_value(getattr(item, "model_capability_profile_json", "{}"), {}),
        cacheable_prefix_tokens=getattr(item, "cacheable_prefix_tokens", 0),
        reasoning_budget_state=getattr(item, "reasoning_budget_state", ""),
        evidence_sketch_status=getattr(item, "evidence_sketch_status", ""),
        evidence_sketch_coverage=getattr(item, "evidence_sketch_coverage", 0.0),
        deterministic_prework_status=getattr(item, "deterministic_prework_status", ""),
        output_governor_status=getattr(item, "output_governor_status", ""),
        early_close_status=getattr(item, "early_close_status", ""),
        cancelled_output_tokens=getattr(item, "cancelled_output_tokens", 0),
        provider_payload_compiler_status=getattr(item, "provider_payload_compiler_status", ""),
        payload_bytes_before=getattr(item, "payload_bytes_before", 0),
        payload_bytes_after=getattr(item, "payload_bytes_after", 0),
        payload_bytes_avoided=getattr(item, "payload_bytes_avoided", 0),
        payload_tokens_avoided=getattr(item, "payload_tokens_avoided", 0),
        session_memory_status=getattr(item, "session_memory_status", ""),
        session_memory_tokens_saved=getattr(item, "session_memory_tokens_saved", 0),
        memory_facts_used=getattr(item, "memory_facts_used", 0),
        tool_result_cache_status=getattr(item, "tool_result_cache_status", ""),
        tool_result_cache_hit=bool(getattr(item, "tool_result_cache_hit", False)),
        tool_result_tokens_saved=getattr(item, "tool_result_tokens_saved", 0),
        stream_coalesced_subscribers=getattr(item, "stream_coalesced_subscribers", 0),
        capability_route_reason=getattr(item, "capability_route_reason", ""),
        capability_score=getattr(item, "capability_score", 0.0),
        calibration_policy_version=getattr(item, "calibration_policy_version", 1),
        output_contract_tokens_saved=getattr(item, "output_contract_tokens_saved", 0),
        verifier_receipt_status=getattr(item, "verifier_receipt_status", ""),
        verifier_receipt_count=getattr(item, "verifier_receipt_count", 0),
        quality_fallback_state=str(quality_fallback.get("state") or ""),
        quality_fallback_reason=str(quality_fallback.get("reason") or ""),
        decision_trace=decision_trace,
        error_code=item.error_code,
        created_at=serialize_dt(item.created_at),
    )


def profile_out(item: ByteRouterProfile) -> RouterProfileOut:
    return RouterProfileOut(
        id=item.id,
        slug=item.slug,
        label=item.label,
        router_kind=item.router_kind,
        router_label=ROUTER_KIND_LABELS.get(item.router_kind, item.router_kind),
        efficient_alias=item.efficient_alias,
        strong_alias=item.strong_alias,
        threshold=item.threshold,
        artifact_ref=item.artifact_ref,
        status=item.status,
        created_at=serialize_dt(item.created_at),
    )


def calibration_out(item: ByteCalibrationRun) -> CalibrationOut:
    import json

    return CalibrationOut(
        id=item.id,
        profile_slug=item.profile_slug,
        target_strong_route_pct=item.target_strong_route_pct,
        threshold=item.threshold,
        sample_count=item.sample_count,
        metrics=json.loads(item.metrics_json or "{}"),
        status=item.status,
        created_at=serialize_dt(item.created_at),
    )


def evaluation_out(item: ByteEvaluationRun) -> EvaluationOut:
    import json

    return EvaluationOut(
        id=item.id,
        profile_slug=item.profile_slug,
        benchmark_label=item.benchmark_label,
        sample_count=item.sample_count,
        metrics=json.loads(item.metrics_json or "{}"),
        chart=json.loads(item.chart_json or "[]"),
        status=item.status,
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


def compressor_profile_out(item: ByteCompressorProfile) -> CompressorProfileOut:
    import json

    return CompressorProfileOut(
        id=item.id,
        slug=item.slug,
        label=item.label,
        enabled=item.enabled,
        target_rate=item.target_rate,
        force_tokens=json.loads(item.force_tokens_json or "[]"),
        status=item.status,
        created_at=serialize_dt(item.created_at),
    )


def kv_cache_policy_out(item: ByteKVCachePolicy) -> KVCachePolicyOut:
    return KVCachePolicyOut(
        id=item.id,
        slug=item.slug,
        label=item.label,
        enabled=item.enabled,
        chunk_tokens=item.chunk_tokens,
        hot_context_tokens=item.hot_context_tokens,
        warm_context_tokens=item.warm_context_tokens,
        archive_context_tokens=item.archive_context_tokens,
        provider_cache_tokens=item.provider_cache_tokens,
        admission_min_tokens=item.admission_min_tokens,
        ttl_seconds=item.ttl_seconds,
        status=item.status,
        created_at=serialize_dt(item.created_at),
    )


def _native_kv_placement(raw: str) -> list[dict[str, object]]:
    import json

    placement = json.loads(raw or "[]")
    if not isinstance(placement, list):
        return []
    normalized: list[dict[str, object]] = []
    for item in placement:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        row["tier"] = native_kv_tier(str(row.get("tier") or ""))
        normalized.append(row)
    return normalized


def kv_cache_event_out(item: ByteKVCacheEvent) -> KVCacheEventOut:
    return KVCacheEventOut(
        id=item.id,
        policy_slug=item.policy_slug,
        alias=item.alias,
        surface=item.surface,
        prompt_hash=item.prompt_hash,
        chunk_count=item.chunk_count,
        hit_chunks=item.hit_chunks,
        miss_chunks=item.miss_chunks,
        total_tokens=item.total_tokens,
        hit_tokens=item.hit_tokens,
        miss_tokens=item.miss_tokens,
        hit_rate=item.hit_rate,
        ttft_saved_ms=item.ttft_saved_ms,
        transfer_ms=item.transfer_ms,
        kv_footprint_mb=item.kv_footprint_mb,
        context_reuse_state="warm" if item.hit_tokens else "cold",
        provider_cache_state="not_reported",
        cached_input_tokens=0,
        cache_savings_source="latency_only",
        placement=_native_kv_placement(item.placement_json or "[]"),
        created_at=serialize_dt(item.created_at),
    )


def _extract_bearer_token(authorization: str | None, x_api_key: str | None, api_key_header: str | None = None) -> tuple[str | None, bool]:
    """Resolve the raw API key the caller presented and whether any credential was present.

    Auth scheme contract (BV-073):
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
    session: AsyncSession = Depends(get_session),
) -> ByteClientKey:
    token, credential_present = _extract_bearer_token(authorization, x_api_key, api_key_header)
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
    result = await session.execute(
        select(ByteModelConnection)
        .where(ByteModelConnection.org_id == org_id)
        .order_by(ByteModelConnection.id.desc())
    )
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
    model: str,
    input_tokens: int,
    cache_read_tokens: int,
) -> None:
    """Mint a BILLABLE embeddings ByteRequest + usage-ledger row (Wave 2).

    Embeddings wrote NO billable row before - they were free/invisible. This mints an embedding BCU (the
    embedded tokens metered at the optimization-input SKU and cache-served tokens at the cache-read SKU) so usage is
    metered uniformly with chat/compare/media. A free/dev client key (a non-empty ``preset`` of free/dev or
    an inactive key) is recorded billable=False. byte_supplier_cost is 0 here (no priced embeddings alias).
    Never raises into the embeddings response path."""
    try:
        plan = await _org_plan_slug(session, org_id)
        mode = await _org_provider_mode(session, org_id)
        rate_card = await _resolve_bcu_rate_card(session, org_id, plan)
        preset = str(getattr(api_key, "preset", "") or "").lower()
        billable = preset not in {"free", "dev", "internal"}
        meter = byte_bcu.meter_embedding(
            plan=plan,
            per_bcu_rate_usd=rate_card.get("rate_usd"),
            input_tokens=max(0, int(input_tokens)),
            cache_read_tokens=max(0, int(cache_read_tokens)),
            provider_supplier_cost_micro_usd=0,
            provider_mode=mode,
            billable=billable,
        )
        record_fields = {
            **meter.as_record_fields(),
            "byte_supplier_cost_micro_usd": 0,
            "bcu_rate_snapshot_id": str(rate_card.get("snapshot_id") or ""),
            "invoice_currency": get_settings().billing_currency_default.upper(),
            "_meter": meter,
        }
        provider_skipped = max(0, int(input_tokens)) == 0 and max(0, int(cache_read_tokens)) > 0
        record = ByteRequest(
            org_id=org_id,
            surface="byte_embeddings",
            alias=str(model or "byte-embeddings"),
            status="ok",
            tokens_in=max(0, int(input_tokens)) + max(0, int(cache_read_tokens)),
            tokens_out=0,
            cost_usd=0.0,
            raw_cost_usd=0.0,
            byte_cost_usd=0.0,
            savings_usd=0.0,
            usage_source="embeddings",
            provider_call_skipped=provider_skipped,
            cache_layer="hit" if provider_skipped else "miss",
            **_record_fields_for_columns(record_fields),
        )
        session.add(record)
        await session.flush()
        await record_usage_ledger(session, org_id=org_id, request_id=record.id, surface="byte_embeddings", record_fields=record_fields)
        await session.commit()
    except Exception:
        with contextlib.suppress(Exception):
            await session.rollback()


def create_app() -> FastAPI:
    settings = get_settings()
    # redirect_slashes=False: Starlette's default 307 redirect on a trailing-slash
    # mismatch (POST /v1/chat/completions/) downgraded https->http behind the proxy and
    # made redirect-following clients (requests/axios/Go) re-send the Bearer key over
    # cleartext http. With it off, a trailing-slash /v1/* simply 404s (handled into the
    # OpenAI/Anthropic error envelope) -- the key is never re-transmitted over http.
    app = FastAPI(title=">b_", version="0.1.0", lifespan=lifespan, redirect_slashes=False)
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
        # BV-019: the verbose engine/adapter/plan/model/base-url state is internal config and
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
        engine_status_value = await _probe(engine_runtime_status(session, org_id=getattr(current, "org_id", None)))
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
        return {
            "logo": ">b_",
            "icon": ">b_",
            "engine": await engine_runtime_status(session, org_id=getattr(current, "org_id", None)),
            "modules": [
                "Byte Native Providers",
                "Byte Native Action Set",
                "Byte Verified Work Reuse",
                "Byte Context Distill",
                "Byte RAG Budget Controller",
                "Byte Tool Contract Gate",
                "Byte Output Bound",
                "Byte Repair Not Retry",
                "Byte Savings Ledger",
                "Byte Gateway SLO Scheduler",
                "Byte Batch Offline",
                "Byte Runtime Evidence",
                "Byte Metrics",
                "Byte Audit",
            ],
        }

    @app.get("/api/v1/attest/verify-key")
    async def attest_verify_key(current: CurrentUser = Depends(require_user_or_dev)) -> dict[str, str]:
        """Return the authenticated caller's per-org verify material (the HMAC key + its
        fingerprint) so the CLI's default `receipt verify` / `prove verify` path works
        WITHOUT the user pasting an unrelated --key. The signing is symmetric HMAC, so the
        verifier needs the same per-org key the server derives; the gateway API key is NOT
        that key (which is why a fresh receipt/proof reported a fingerprint mismatch).

        This is per-org SECRET material: org-scoped and authenticated only (never anonymous),
        and Cache-Control: no-store is set on every /api/* response by the security layer."""
        org_id = int(getattr(current, "org_id", 0) or 0)
        return byte_attest.verify_key_material_for_org(org_id)

    @app.post("/api/v1/batch/chat")
    async def submit_batch_chat(
        payload: ChatRequest,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        try:
            return await submit_chat_as_batch(session, payload, org_id=getattr(current, "org_id", None))
        except ValueError as exc:
            code = str(exc).split(":", 1)[0] or "BYTE_BATCH_SUBMIT_FAILED"
            status_code = 503 if code == "BYTE_BATCH_ROUTING_DISABLED" else 400
            raise HTTPException(status_code=status_code, detail=code) from exc

    @app.get("/api/v1/engine/status")
    async def get_engine_status(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await engine_runtime_status(session, org_id=getattr(current, "org_id", None))

    @app.post("/api/v1/engine/start")
    async def start_engine_endpoint(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await start_engine_runtime(session, org_id=getattr(current, "org_id", None))

    @app.post("/api/v1/engine/stop")
    async def stop_engine_endpoint(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await stop_engine_runtime(session, org_id=getattr(current, "org_id", None))

    @app.get("/api/v1/engine/profiles", response_model=list[EngineProfileOut])
    async def get_engine_profiles(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[EngineProfileOut]:
        return [await engine_profile_out(item) for item in await list_engine_profiles(session, org_id=getattr(current, "org_id", None))]

    @app.post("/api/v1/engine/profiles", response_model=EngineProfileOut)
    async def add_engine_profile(payload: EngineProfileCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> EngineProfileOut:
        try:
            item = await create_engine_profile(session, **payload.model_dump(), org_id=getattr(current, "org_id", None))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return await engine_profile_out(item)

    @app.post("/api/v1/engine/profiles/{slug}/launch-plan", response_model=EngineLaunchPlanOut)
    async def create_engine_launch_plan(slug: str, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> EngineLaunchPlanOut:
        try:
            plan = await engine_profile_launch_plan(session, slug, org_id=getattr(current, "org_id", None))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ENGINE_PROFILE_NOT_FOUND")
        return EngineLaunchPlanOut(**plan)

    @app.post("/api/v1/engine/profiles/{slug}/start", response_model=EngineRunOut)
    async def start_engine_profile_endpoint(slug: str, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> EngineRunOut:
        try:
            run = await start_engine_profile(session, slug, org_id=getattr(current, "org_id", None))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ENGINE_PROFILE_NOT_FOUND")
        return EngineRunOut(**run)

    @app.post("/api/v1/engine/profiles/{slug}/stop", response_model=EngineRunOut)
    async def stop_engine_profile_endpoint(slug: str, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> EngineRunOut:
        try:
            run = await stop_engine_profile(session, slug, org_id=getattr(current, "org_id", None))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ENGINE_PROFILE_NOT_FOUND")
        return EngineRunOut(**run)

    @app.get("/api/v1/compressor/health")
    async def get_compressor_health(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        return await compressor_health(session)

    @app.post("/api/v1/compressor/profiles", response_model=CompressorProfileOut, dependencies=[Depends(require_user_or_dev)])
    async def add_compressor_profile(payload: CompressorProfileCreate, session: AsyncSession = Depends(get_session)) -> CompressorProfileOut:
        item = await create_compressor_profile(
            session,
            slug=payload.slug,
            label=payload.label,
            enabled=payload.enabled,
            target_rate=payload.target_rate,
            force_tokens=payload.force_tokens,
        )
        return compressor_profile_out(item)

    @app.get("/api/v1/compressor/profiles", response_model=list[CompressorProfileOut], dependencies=[Depends(require_user_or_dev)])
    async def get_compressor_profiles(session: AsyncSession = Depends(get_session)) -> list[CompressorProfileOut]:
        return [compressor_profile_out(item) for item in await list_compressor_profiles(session)]

    @app.post("/api/v1/compressor/preview", response_model=CompressorPreviewOut, dependencies=[Depends(require_user_or_dev)])
    async def compressor_preview(payload: CompressorPreviewCreate) -> CompressorPreviewOut:
        # The sentence-level compression engine was removed after the value audit convicted it;
        # the preview honestly reports an identity transform until byte_context_engine replaces it.
        messages = [message.model_dump() for message in payload.messages]
        tokens = sum(approx_tokens(str(message.get("content") or "")) for message in messages)
        return CompressorPreviewOut(
            profile_slug=payload.profile_slug,
            status="layer_removed",
            original_tokens=tokens,
            compressed_tokens=tokens,
            compression_ratio=1.0,
            saved_tokens=0,
            latency_ms=0,
            messages=messages,
        )

    @app.get("/api/v1/kv-cache/health")
    async def get_kv_cache_health(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        return await kv_cache_health(session, org_id=getattr(current, "org_id", None))

    @app.post("/api/v1/kv-cache/policies", response_model=KVCachePolicyOut)
    async def add_kv_cache_policy(payload: KVCachePolicyCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> KVCachePolicyOut:
        item = await create_kv_cache_policy(
            session,
            slug=payload.slug,
            label=payload.label,
            enabled=payload.enabled,
            chunk_tokens=payload.chunk_tokens,
            hot_context_tokens=payload.hot_context_tokens,
            warm_context_tokens=payload.warm_context_tokens,
            archive_context_tokens=payload.archive_context_tokens,
            provider_cache_tokens=payload.provider_cache_tokens,
            admission_min_tokens=payload.admission_min_tokens,
            ttl_seconds=payload.ttl_seconds,
            org_id=getattr(current, "org_id", None),
        )
        return kv_cache_policy_out(item)

    @app.get("/api/v1/kv-cache/policies", response_model=list[KVCachePolicyOut])
    async def get_kv_cache_policies(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[KVCachePolicyOut]:
        return [kv_cache_policy_out(item) for item in await list_kv_cache_policies(session, org_id=getattr(current, "org_id", None))]

    @app.post("/api/v1/kv-cache/plan", response_model=KVCachePlanOut)
    async def kv_cache_plan(payload: KVCachePlanCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> KVCachePlanOut:
        try:
            plan = await execute_kv_cache_plan(
                session,
                alias=payload.alias,
                messages=[message.model_dump() for message in payload.messages],
                surface="byte_kv_preview",
                policy_slug=payload.policy_slug,
                org_id=getattr(current, "org_id", None),
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_KV_CACHE_POLICY_NOT_FOUND")
        return KVCachePlanOut(**plan)

    @app.get("/api/v1/kv-cache/events", response_model=list[KVCacheEventOut])
    async def get_kv_cache_events(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[KVCacheEventOut]:
        return [kv_cache_event_out(item) for item in await list_kv_cache_events(session, org_id=getattr(current, "org_id", None))]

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
            item = await create_alias(session, payload.endpoint_id, payload.alias, payload.model_ref, payload.input_price_per_million, payload.output_price_per_million, org_id=getattr(current, "org_id", None))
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
        overrides_json = ""
        # A key's optimization profile is the channel _apply_key_profile rebuilds into the request
        # (OptimizationOverrides). Fold any KeyCreate.scope into the SAME dict so the stored profile
        # carries scope.session/scope.tool, which services threads into request.metadata. Defensive
        # getattr keeps this compiling before the schema field lands; an OptimizationOverrides without
        # a scope field drops it via exclude_none (never-worse).
        overrides_in: dict[str, Any] = dict(payload.optimization_overrides or {})
        scope = getattr(payload, "scope", None)
        if scope:
            overrides_in["scope"] = scope.model_dump(exclude_none=True) if hasattr(scope, "model_dump") else scope
        if overrides_in:
            try:
                overrides_json = json.dumps(OptimizationOverrides(**overrides_in).model_dump(exclude_none=True))
            except Exception:
                raise HTTPException(status_code=400, detail="BYTE_OPTIMIZATION_OVERRIDES_INVALID")
        raw, record = await create_client_key(
            session,
            payload.name,
            created_by=current.id if current else "",
            org_id=getattr(current, "org_id", None),
            preset=payload.preset,
            optimization_overrides_json=overrides_json,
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
        # An optional preset on the rotate body (the CLI sends --preset) is carried onto the new
        # key; an absent/empty body leaves the existing preset untouched (unchanged behaviour).
        try:
            raw, record = await rotate_client_key(session, key_id, org_id=getattr(current, "org_id", 0) or 0, preset=body.preset if body else None)
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_KEY_NOT_FOUND")
        return KeyCreateOut(key=raw, record=key_out(record))

    @app.get("/api/v1/router/health")
    async def router_health(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> dict[str, Any]:
        summary = await metrics_summary(session, org_id=getattr(current, "org_id", None))
        runtime = router_runtime_status()
        return {
            "status": "ready",
            "profiles": summary["router_profiles"],
            "decisions": summary["router_decisions"],
            "runtime": runtime["status"],
            "runtime_configured": runtime["configured"],
            "source_ready": runtime["source_ready"],
        }

    @app.get("/api/v1/router/kinds")
    async def router_kinds() -> list[dict[str, str]]:
        return [{"kind": kind, "label": label} for kind, label in ROUTER_KIND_LABELS.items()]

    @app.post("/api/v1/router/profiles", response_model=RouterProfileOut)
    async def add_router_profile(payload: RouterProfileCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> RouterProfileOut:
        try:
            item = await create_router_profile(
                session,
                slug=payload.slug,
                label=payload.label,
                router_kind=payload.router_kind,
                efficient_alias=payload.efficient_alias,
                strong_alias=payload.strong_alias,
                threshold=payload.threshold,
                artifact_ref=payload.artifact_ref,
                artifact_config=payload.artifact_config,
                org_id=getattr(current, "org_id", 0) or 0,
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ALIAS_NOT_CONFIGURED")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return profile_out(item)

    @app.get("/api/v1/router/profiles", response_model=list[RouterProfileOut])
    async def get_router_profiles(session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> list[RouterProfileOut]:
        return [profile_out(item) for item in await list_router_profiles(session, org_id=getattr(current, "org_id", None))]

    @app.post("/api/v1/router/decide", response_model=RouterDecisionOut)
    async def router_decide(payload: RouterDecisionRequest, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> RouterDecisionOut:
        prompt = next((message.content for message in reversed(payload.messages) if message.role == "user"), payload.messages[-1].content)
        try:
            decision = await decide_route(session, payload.profile_slug, prompt, "byte_workbench", org_id=getattr(current, "org_id", None))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ROUTER_PROFILE_NOT_FOUND")
        return RouterDecisionOut(**decision.model_dump())

    @app.post("/api/v1/router/calibrations", response_model=CalibrationOut)
    async def create_calibration(payload: CalibrationCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> CalibrationOut:
        try:
            item = await run_calibration(session, payload.profile_slug, payload.target_strong_route_pct, payload.samples, org_id=getattr(current, "org_id", None))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ROUTER_PROFILE_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return calibration_out(item)

    @app.get("/api/v1/router/calibrations", response_model=list[CalibrationOut], dependencies=[Depends(require_user_or_dev)])
    async def get_calibrations(session: AsyncSession = Depends(get_session)) -> list[CalibrationOut]:
        return [calibration_out(item) for item in await list_calibration_runs(session)]

    @app.post("/api/v1/router/evaluations", response_model=EvaluationOut)
    async def create_evaluation(payload: EvaluationCreate, session: AsyncSession = Depends(get_session), current: CurrentUser | None = Depends(require_user_or_dev)) -> EvaluationOut:
        try:
            item = await run_evaluation(session, payload.profile_slug, payload.benchmark_label, payload.samples, org_id=getattr(current, "org_id", None))
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_ROUTER_PROFILE_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return evaluation_out(item)

    @app.get("/api/v1/router/evaluations", response_model=list[EvaluationOut], dependencies=[Depends(require_user_or_dev)])
    async def get_evaluations(session: AsyncSession = Depends(get_session)) -> list[EvaluationOut]:
        return [evaluation_out(item) for item in await list_evaluation_runs(session)]

    def _planner_enabled_or_404() -> None:
        # Default-OFF feature gate (BYTE_WORKLOAD_PLANNER). With the flag off the planner endpoints
        # 404 "feature-off" so production behaviour is exactly today (no plan rows, no surface).
        if not get_settings().workload_planner_enabled:
            raise HTTPException(status_code=404, detail="BYTE_WORKLOAD_PLANNER_DISABLED")

    @app.post("/api/v1/plan", response_model=None)
    async def create_workload_plan(
        payload: dict[str, Any],
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """BAWP: compile a coding task (or a recorded session) into a NO-EXECUTION costed plan IR.
        Mutates no live traffic: each node is costed by a dry-run route plus a triad projection."""
        _planner_enabled_or_404()
        task = str(payload.get("task") or "").strip()
        if not task and not payload.get("from_session"):
            raise HTTPException(status_code=400, detail="BYTE_WORKLOAD_PLAN_TASK_REQUIRED")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        return await build_workload_plan(
            session, int(org_id),
            task=task,
            model=(str(payload.get("model")) if payload.get("model") else None),
            preset=(str(payload.get("preset")) if payload.get("preset") else None),
            from_session=(str(payload.get("from_session")) if payload.get("from_session") else None),
        )

    @app.post("/api/v1/plan/{plan_ref}/execute", response_model=None)
    async def execute_workload_plan_endpoint(
        plan_ref: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """BAWP --execute: run the signed plan + reconcile projected-vs-actual by request_id.

        ``plan_ref`` accepts the numeric plan id or the 64-hex plan_hash from the dry-run IR,
        so the CLI's compiled-plan identifier works end to end (a hash used to 422 here)."""
        _planner_enabled_or_404()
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
        """BAWP plan verify (single observation, no DAG/statistical claim)."""
        _planner_enabled_or_404()
        task = str(payload.get("task") or "").strip()
        if not task:
            raise HTTPException(status_code=400, detail="BYTE_WORKLOAD_PLAN_TASK_REQUIRED")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            return await verify_workload_plan(session, int(org_id), task=task)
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
        sessions. Each entry is the rendered bundle contract the CLI lists from. ``label`` filters
        to bundles recorded under that session label (the CLI's `runs --label` was previously a
        dead flag because this route ignored it)."""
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
        """F-proof run-diff: counterfactually replay a recorded bundle against a different
        model/preset with the recorded TOOL RESULTS PINNED, then diff cost / latency /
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
                to_model=(str(payload.get("to_model")) if payload.get("to_model") else None),
                to_preset=(str(payload.get("to_preset")) if payload.get("to_preset") else None),
                samples=(int(payload["samples"]) if str(payload.get("samples") or "").strip().isdigit() else None),
                generated_at=datetime.now(UTC).isoformat(),
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="BYTE_RUN_BUNDLE_NOT_FOUND")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/router/train", response_model=None)
    async def train_router(
        payload: dict[str, Any] | None = None,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Train the per-org learned router from compare-pair outcomes and promote shadow->active
        when it beats the heuristic on a held-out time split. Idempotent: each call writes one new
        versioned model row and only flips it live if it clears the gate."""
        kind = str((payload or {}).get("kind") or "byte_matrix")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            item = await train_router_model(session, int(org_id), kind)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "kind": item.kind,
            "version": item.version,
            "status": item.status,
            "auc": item.auc,
            "holdout_pgr": item.holdout_pgr,
            "n_train": item.n_train,
            "promoted": item.status == "active",
        }

    @app.post("/api/v1/rag/reranker/train", response_model=None)
    async def train_reranker(
        payload: dict[str, Any] | None = None,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Train this org's learned reranker (R3) from recorded rerank-trace telemetry and promote
        shadow->active when it beats the lexical-fusion cold-start on a held-out split. Idempotent."""
        kind = str((payload or {}).get("kind") or "byte_rag_rerank")
        org_id = int(getattr(current, "org_id", 0) or 0) or (await ensure_org(session)).id
        try:
            item = await train_reranker_model(session, int(org_id), kind)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "kind": item.kind,
            "version": item.version,
            "status": item.status,
            "auc": item.auc,
            "holdout_pgr": item.holdout_pgr,
            "n_train": item.n_train,
            "promoted": item.status == "active",
        }

    @app.post("/api/v1/optimizers/train-global", response_model=None)
    async def train_global_optimizers(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Train the GLOBAL-default compressor + reranker (from the realistic-benchmark telemetry)
        and promote each when it beats the heuristic on a held-out split. These are the models every
        new org inherits via the loader fallback before any of its own data has accrued."""
        return await train_global_models(session)

    @app.post("/api/v1/optimizers/retrain", response_model=None)
    async def retrain_optimizers(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        """Retrain every learned phase — the global defaults plus each org that has accrued
        telemetry — promoting only those that beat the heuristic on a held-out split. Idempotent and
        holdout-gated; intended for a scheduled trigger (e.g. an AWS EventBridge rule)."""
        return await retrain_learned_models(session)

    @app.get("/api/v1/router/workflow-runs", response_model=list[WorkflowRunOut], dependencies=[Depends(require_user_or_dev)])
    async def workflow_runs(session: AsyncSession = Depends(get_session)) -> list[WorkflowRunOut]:
        return [workflow_out(item) for item in await list_workflow_runs(session)]

    @app.get("/api/v1/router/brand-scan")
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
        """OpenAI-compatible model listing. Lets clients (OpenCode, Continue.dev,
        litellm, cline, etc.) discover the org's enabled aliases instead of
        deriving a synthetic provider id from the base URL. The ids are the org's
        REAL alias names so a discovery-driven harness pins a model that round-trips
        back through resolve_alias (exact match); a slug-mangled id would not resolve
        and would 404 the very model the listing advertised. Accounts without an enabled
        alias return an empty list so discovery never claims an unroutable model is ready."""
        result = await session.execute(
            select(ByteAlias)
            .where(ByteAlias.org_id == api_key.org_id)
            .where(ByteAlias.enabled.is_(True))
            .order_by(ByteAlias.id.asc())
        )
        aliases = list(result.scalars())
        created = int(datetime.now(UTC).timestamp())
        data = [
            {
                "id": alias.alias,
                "object": "model",
                "created": created,
                "owned_by": "byte",
            }
            for alias in aliases
        ]
        if data:
            data.insert(0, {"id": "auto", "object": "model", "created": created, "owned_by": "byte"})
        return {"object": "list", "data": data}

    @app.get("/v1/models/{model_id:path}", response_model=None)
    async def compatible_model(
        model_id: str,
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | JSONResponse:
        query = select(ByteAlias).where(ByteAlias.org_id == api_key.org_id, ByteAlias.enabled.is_(True))
        if model_id != "auto":
            query = query.where(ByteAlias.alias == model_id)
        alias = (await session.execute(query.order_by(ByteAlias.id.asc()).limit(1))).scalar_one_or_none()
        if alias is None:
            return _openai_error("BYTE_MODEL_NOT_FOUND", 404, message="the requested model is not enabled for this account")
        return {
            "id": model_id if model_id == "auto" else alias.alias,
            "object": "model",
            "created": int(datetime.now(UTC).timestamp()),
            "owned_by": "byte",
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def compatible_chat(payload: ChatRequest, request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)) -> dict[str, Any] | StreamingResponse | JSONResponse:
        _apply_key_profile(payload, api_key, request)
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
        return {
            "id": _chat_completion_id(metrics),
            "object": "chat.completion",
            "created": _created_ts(metrics),
            "model": _resolved_model_echo(metrics, payload.model),
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": usage,
        }

    @app.post("/v1/completions", response_model=None)
    async def compatible_completion(payload: dict[str, Any], http_request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)) -> dict[str, Any] | JSONResponse:
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list):
            prompt = "\n".join(str(item) for item in prompt)
        stop = payload.get("stop")
        metadata = payload.get("metadata")
        request = ChatRequest(
            model=str(payload.get("model") or "byte-default"),
            messages=[{"role": "user", "content": str(prompt)}],
            temperature=payload.get("temperature"),
            # max_completion_tokens is an accepted alias for max_tokens here too.
            max_tokens=payload.get("max_tokens") if payload.get("max_tokens") is not None else payload.get("max_completion_tokens"),
            top_p=payload.get("top_p"),
            stop=stop if isinstance(stop, str | list) else None,
            tools=payload.get("tools") if isinstance(payload.get("tools"), list) else None,
            tool_choice=payload.get("tool_choice"),
            metadata=metadata if isinstance(metadata, dict) else {},
            # stream is forwarded so quota/agentic/SLO classification see it; the response is built
            # from the non-streaming pipeline -- /v1/completions has no chat-style SSE framing, so
            # we do not invent one (legacy text_completion stream shape is unused elsewhere).
            stream=bool(payload.get("stream")),
        )
        _apply_key_profile(request, api_key, http_request)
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
        return {
            "id": _text_completion_id(metrics),
            "object": "text_completion",
            "created": _created_ts(metrics),
            "model": _resolved_model_echo(metrics, request.model),
            "choices": [{"index": 0, "text": content, "finish_reason": finish_reason}],
            "usage": usage,
        }

    @app.post("/v1/messages", response_model=None)
    async def compatible_messages(payload: dict[str, Any], http_request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)) -> dict[str, Any] | StreamingResponse | JSONResponse:
        try:
            request = anthropic_to_chat_request(payload)
        except ValueError as exc:
            return _anthropic_error(str(exc), 400)
        _apply_key_profile(request, api_key, http_request)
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
    async def compatible_responses(payload: dict[str, Any], http_request: Request, session: AsyncSession = Depends(get_session), api_key: ByteClientKey = Depends(require_api_key)) -> dict[str, Any] | StreamingResponse | JSONResponse:
        """OpenAI Responses surface. Normalizes the Responses body into a ChatRequest and routes
        through the SAME pipeline as chat/completions (quota + agentic-on-tools + streaming-agentic),
        then re-shapes the result into a Responses object. Streaming returns the chat-style SSE stream
        -- Responses-capable harnesses pointed at a compat gateway accept it."""
        try:
            request = _responses_to_chat_request(payload)
        except ValueError as exc:
            return _openai_error(str(exc), 400)
        _apply_key_profile(request, api_key, http_request)
        if request.stream:
            try:
                return await _stream_chat_response(session, request, "byte_responses", api_key.org_id)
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
        return _responses_object(content, metrics, request.model)

    @app.post("/v1/embeddings", response_model=None)
    async def compatible_embeddings(
        payload: dict[str, Any],
        session: AsyncSession = Depends(get_session),
        api_key: ByteClientKey = Depends(require_api_key),
    ) -> dict[str, Any] | JSONResponse:
        """OpenAI-compatible embeddings. Vectors come from (a) the org's configured embeddings-capable
        provider connection (or BYTE_EMBEDDINGS_DEFAULT_PROVIDER) via the native transport, else (b) the
        local CPU ONNX embedder when importable/available, else (c) the OpenAI-shaped
        BYTE_EMBEDDINGS_NOT_CONFIGURED error exactly as before (never-worse). Repeats served from the
        content-addressed embedding cache (L1 + persistent L2). Upstream provider errors are folded into
        the OpenAI error envelope with their real code/reason rather than being swallowed."""
        from byte_embedding_cache import cached_embedding, record_embedding

        from .native_adapters import ByteNativeError
        from .native_adapters import embed as native_embed

        model = str(payload.get("model") or "byte-embeddings")
        texts = _embeddings_input_texts(payload.get("input"))
        if not texts:
            return _openai_error("BYTE_EMBEDDINGS_INPUT_REQUIRED", 400, message="input is required")
        if len(texts) > settings.embeddings_max_batch:
            return _openai_error("BYTE_EMBEDDINGS_BATCH_TOO_LARGE", 400, message=f"input exceeds the {settings.embeddings_max_batch}-item embeddings batch limit")
        requested_dims = payload.get("dimensions")
        requested_dims = int(requested_dims) if isinstance(requested_dims, int) and requested_dims > 0 else None
        encoding_format = "base64" if str(payload.get("encoding_format") or "float").lower() == "base64" else "float"

        connection = await _resolve_embeddings_connection(session, api_key.org_id)
        if connection is not None:
            provider = _embeddings_provider_label(str(connection.get("base_url") or ""), str(connection.get("adapter_profile") or ""))
            cache_model = f"{model}:{requested_dims}" if requested_dims else f"{model}"
            # Serve cache hits; collect misses to embed in one upstream call.
            vectors: list[list[float] | None] = [None] * len(texts)
            pending_idx: list[int] = []
            pending_text: list[str] = []
            for i, text_value in enumerate(texts):
                hit = cached_embedding(text_value, model=cache_model, provider=provider) if text_value else None
                if hit is not None:
                    vectors[i] = hit
                else:
                    pending_idx.append(i)
                    pending_text.append(text_value)
            if pending_text:
                try:
                    computed = await native_embed(connection, model, pending_text, timeout_seconds=settings.request_timeout_seconds, dimensions=requested_dims)
                except ByteNativeError as exc:
                    status_code = _status_for_byte_error(exc.code, exc.status)
                    message = f"{exc.code}: {exc.provider_message}" if exc.provider_message else exc.code
                    return _openai_error(exc.code, status_code, message=message, upstream_status=exc.status)
                except Exception:
                    return _openai_error("BYTE_EMBEDDINGS_PROVIDER_FAILED", 502, message="embeddings provider call failed")
                for slot, vec in zip(pending_idx, computed, strict=False):
                    vectors[slot] = vec
                    text_value = texts[slot]
                    if text_value and vec:
                        record_embedding(text_value, vec, model=cache_model, provider=provider)
            data = [
                {"object": "embedding", "embedding": _encode_embedding(vec, encoding_format) if vec else [], "index": i}
                for i, vec in enumerate(vectors)
            ]
            prompt_tokens = sum(approx_tokens(text_value) for text_value in texts)
            embedded_tokens = sum(approx_tokens(text_value) for text_value in pending_text)
            # Wave 2: bill embedded (provider-confirmed) tokens at optimization-input, cache-served tokens at cache-read.
            await _record_embeddings_usage(session, org_id=api_key.org_id, api_key=api_key, model=model, input_tokens=embedded_tokens, cache_read_tokens=prompt_tokens - embedded_tokens)
            return {
                "object": "list",
                "data": data,
                "model": model,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            }

        # Fall back to the local CPU ONNX embedder when no provider connection is configured.
        local_vectors = _local_embed_texts(texts, model)
        if local_vectors is not None:
            data = [
                {"object": "embedding", "embedding": _encode_embedding(vec, encoding_format), "index": i}
                for i, vec in enumerate(local_vectors)
            ]
            prompt_tokens = sum(approx_tokens(text_value) for text_value in texts)
            # Wave 2: mint the billable embeddings BCU row for the local-embedder path too (no cache layer).
            await _record_embeddings_usage(session, org_id=api_key.org_id, api_key=api_key, model=model, input_tokens=prompt_tokens, cache_read_tokens=0)
            return {
                "object": "list",
                "data": data,
                "model": model,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            }

        # Neither a provider connection nor a local embedder is available: today's behaviour.
        return _openai_error("BYTE_EMBEDDINGS_NOT_CONFIGURED", 503, message="no embeddings provider or local embedder configured")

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
            # limit is honored without a page (the CLI always sends it); capped defensively.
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
                "requested_model": item.alias,
                "routed_model": item.selected_alias,
                "model": item.selected_alias or item.alias,
                "route_reason": item.router_kind or item.route_layer,
                "route_confidence": item.decision_score,
                "cache_hit": bool(item.provider_call_skipped),
                "cache_hit_type": ("semantic" if int(item.semantic_hit_tokens or 0) else "exact" if int(item.exact_hit_tokens or 0) else "response") if item.provider_call_skipped else None,
                "savings_pct": (item.savings_usd / raw_cost * 100.0) if raw_cost else 0.0,
                "signed_cost_delta_usd": item.actual_cost_delta_usd or item.cost_delta_usd,
                "signed_latency_delta_ms": item.actual_latency_delta_ms or item.latency_delta_ms,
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
            "route_simple": byte_bcu.SKU_ROUTE_SIMPLE_MICRO_BCU,
            "route_quality": byte_bcu.SKU_ROUTE_QUALITY_MICRO_BCU,
            "route_multi": byte_bcu.SKU_ROUTE_MULTI_MICRO_BCU,
            "opt_input_per_1k": byte_bcu.SKU_OPT_INPUT_MICRO_BCU_PER_1K,
            "opt_output_per_1k": byte_bcu.SKU_OPT_OUTPUT_MICRO_BCU_PER_1K,
            "cache_read_per_1k": byte_bcu.SKU_CACHE_READ_MICRO_BCU_PER_1K,
            "cache_write_per_1k": byte_bcu.SKU_CACHE_WRITE_MICRO_BCU_PER_1K,
            "compression_per_1k": byte_bcu.SKU_COMPRESSION_MICRO_BCU_PER_1K,
            "eval_per_1k": byte_bcu.SKU_EVAL_MICRO_BCU_PER_1K,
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
        sums = (
            await session.execute(
                select(
                    func.coalesce(func.sum(ByteUsageLedger.pass_through_micro_usd), 0),
                    func.coalesce(func.sum(ByteUsageLedger.bcu_fee_micro_usd), 0),
                    func.coalesce(func.sum(ByteUsageLedger.premium_micro_usd), 0),
                    func.coalesce(func.sum(ByteUsageLedger.value_share_micro_usd), 0),
                    func.coalesce(func.sum(ByteUsageLedger.customer_bill_micro_usd), 0),
                ).where(
                    ByteUsageLedger.org_id == int(org_id),
                    ByteUsageLedger.created_at >= period_start,
                    ByteUsageLedger.created_at < period_end,
                )
            )
        ).one()
        pass_through_micro, bcu_micro, premium_micro, value_share_micro, customer_bill_micro = (int(value or 0) for value in sums)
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
        # A signed SAVINGS CERTIFICATE (Wave 4): the current-period signed-savings sample with its 95% CI, the
        # confidence/quality floor, and the EXCLUDED traffic (unverified / no-baseline / non-billable rows that
        # are recorded-but-kept-out-of-proof). Signed with the per-org key via byte_attest so a skeptic verifies
        # it OFFLINE. It attests the INTEGRITY of OUR sample, not provider-countersigned ground truth.
        org_id = current.org_id
        settings = get_settings()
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
        # The PROOF sample is the dual-verified population only (savings_status verified|sampled); everything
        # else is excluded-but-preserved and reported as excluded_traffic so the certificate is leak-proof.
        proof_statuses = {"verified", "sampled"}
        sample_values: list[float] = []
        excluded = {"unverified": 0, "no_baseline": 0, "estimated": 0, "non_billable": 0}
        for row in rows:
            if not bool(getattr(row, "billable", True)):
                excluded["non_billable"] += 1
                continue
            status = str(getattr(row, "savings_status", "") or "estimated")
            if status in proof_statuses:
                sample_values.append(float(getattr(row, "savings_usd", 0.0) or 0.0))
            elif status in excluded:
                excluded[status] += 1
            else:
                excluded["estimated"] += 1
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
            "quality_floor": str(settings.value_share_confidence_floor),
            "min_evidence_n": int(settings.savings_confidence_min_evidence_n),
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
            "quality_floor": str(settings.value_share_confidence_floor),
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

    register_product_routes(app)

    # Registered AFTER the product routes so the specific GET /api/v1/batch/jobs/{job_id}
    # (defined in register_product_routes) is matched before this generic provider-batch
    # poll route. Otherwise "jobs" binds to {provider} here and the handler 422s on the
    # missing alias query — which broke `byte batch poll`.
    @app.get("/api/v1/batch/{provider}/{batch_id}")
    async def get_batch_status(
        provider: str,
        batch_id: str,
        alias: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser | None = Depends(require_user_or_dev),
    ) -> dict[str, Any]:
        try:
            return await poll_chat_batch(
                session,
                alias_name=alias,
                provider=provider,
                batch_id=batch_id,
                org_id=getattr(current, "org_id", None),
            )
        except ValueError as exc:
            code = str(exc).split(":", 1)[0] or "BYTE_BATCH_POLL_FAILED"
            status_code = 503 if code == "BYTE_BATCH_ROUTING_DISABLED" else 400
            raise HTTPException(status_code=status_code, detail=code) from exc
    register_attachment_routes(app, require_api_key)
    register_media_routes(app)
    return app


app = create_app()
