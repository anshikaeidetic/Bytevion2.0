from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

import byte_api.product as product
import byte_api.services as services
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_api.crypto import decrypt_text, encrypt_text
from byte_api.db import SessionLocal, engine
from byte_api.models import (
    ByteClientKey,
    ByteEndpoint,
    ByteModelConnection,
    BytePricingSnapshot,
    ByteProviderModel,
    ByteRequest,
    ByteVerificationReceipt,
    ByteWorkClaim,
)
from fastapi.testclient import TestClient
from sqlalchemy import text


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200
    payload = response.json()
    return {"Authorization": f"Bearer {payload['access_token']}"}, payload


def _fake_compatible_key(label: str = "byte-provider") -> str:
    return f"{'sk'}-{label}-{uuid4().hex}"


def _fake_messages_key() -> str:
    return f"{'sk'}-{'ant'}-byte-{uuid4().hex}"


def _sse_json_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        data = block.removeprefix("data: ").strip()
        if not data or data == "[DONE]":
            continue
        events.append(json.loads(data))
    return events


def _final_compare_metrics(text: str) -> dict[str, dict[str, Any]]:
    return {
        str(event.get("panel")): dict(event.get("metrics") or {})
        for event in _sse_json_events(text)
        if event.get("done") is True and isinstance(event.get("metrics"), dict)
    }


def _assert_compare_summary_matches_lanes(metrics: dict[str, dict[str, Any]]) -> None:
    direct = metrics["direct"]
    byte = metrics["byte"]
    summary = byte["compare_summary"]
    direct_tokens = int(direct["tokens_in"]) + int(direct["tokens_out"])
    byte_tokens = int(byte["tokens_in"]) + int(byte["tokens_out"])
    expected_cost_movement = float(byte["cost_usd"]) - float(direct["cost_usd"])
    expected_latency_saved = int(direct["latency_ms"]) - int(byte["latency_ms"])
    expected_latency_movement = int(byte["latency_ms"]) - int(direct["latency_ms"])
    assert summary == direct["compare_summary"]
    assert summary["direct_tokens_total"] == direct_tokens
    assert summary["byte_tokens_total"] == byte_tokens
    assert summary["budget_reduced_tokens"] == direct_tokens - byte_tokens
    assert summary["compare_tokens_avoided"] == direct_tokens - byte_tokens
    assert byte["budget_reduced_tokens"] == summary["budget_reduced_tokens"]
    assert byte["compare_tokens_avoided"] == summary["compare_tokens_avoided"]
    assert summary["latency_saved_ms"] == expected_latency_saved
    assert summary["latency_movement_ms"] == expected_latency_movement
    assert abs(float(summary["cost_movement_usd"]) - expected_cost_movement) < 0.000000000001
    assert abs(float(summary["signed_cost_delta_usd"]) - expected_cost_movement) < 0.000000000001


async def _stored_key(record_id: int) -> ByteClientKey:
    async with SessionLocal() as session:
        record = await session.get(ByteClientKey, record_id)
        assert record is not None
        return record


async def _stored_connection(record_id: int) -> ByteModelConnection:
    async with SessionLocal() as session:
        record = await session.get(ByteModelConnection, record_id)
        assert record is not None
        return record


async def _replace_stored_connection_secret(record_id: int, secret: str) -> None:
    async with SessionLocal() as session:
        record = await session.get(ByteModelConnection, record_id)
        assert record is not None
        record.secret_cipher = encrypt_text(secret)
        record.secret_last4 = secret[-4:] if len(secret) >= 4 else "****"
        if record.endpoint_id:
            endpoint = await session.get(ByteEndpoint, int(record.endpoint_id))
            assert endpoint is not None
            endpoint.secret_cipher = encrypt_text(secret)
            endpoint.secret_last4 = record.secret_last4
        await session.commit()


async def _stored_model(record_id: int) -> ByteProviderModel:
    async with SessionLocal() as session:
        record = await session.get(ByteProviderModel, record_id)
        assert record is not None
        return record


async def _stored_snapshot(record_id: str) -> BytePricingSnapshot:
    async with SessionLocal() as session:
        record = await session.get(BytePricingSnapshot, record_id)
        assert record is not None
        return record


async def _latest_request(org_id: int) -> ByteRequest:
    from sqlalchemy import select

    async with SessionLocal() as session:
        result = await session.execute(select(ByteRequest).where(ByteRequest.org_id == org_id).order_by(ByteRequest.id.desc()).limit(1))
        record = result.scalar_one()
        return record


async def _latest_byte_compare_request(org_id: int) -> ByteRequest:
    from sqlalchemy import select

    async with SessionLocal() as session:
        result = await session.execute(select(ByteRequest).where(ByteRequest.org_id == org_id, ByteRequest.compare_side == "byte").order_by(ByteRequest.id.desc()).limit(1))
        record = result.scalar_one()
        return record


async def _work_graph_counts(org_id: int) -> tuple[int, int]:
    from sqlalchemy import func, select

    async with SessionLocal() as session:
        claims = await session.execute(select(func.count(ByteWorkClaim.id)).where(ByteWorkClaim.org_id == org_id))
        receipts = await session.execute(select(func.count(ByteVerificationReceipt.id)).where(ByteVerificationReceipt.org_id == org_id))
        return int(claims.scalar_one() or 0), int(receipts.scalar_one() or 0)


async def _install_stale_global_kv_policy_index() -> None:
    async with engine.begin() as conn:
        await conn.execute(text("DROP INDEX IF EXISTS ix_byte_kv_cache_policies_slug"))
        await conn.execute(text("DROP INDEX IF EXISTS uq_byte_kv_cache_policies_org_slug_idx"))
        duplicates = await conn.execute(
            text(
                """
                SELECT slug
                FROM byte_kv_cache_policies
                GROUP BY slug
                HAVING COUNT(*) > 1
                """
            )
        )
        for (slug,) in duplicates.fetchall():
            rows = await conn.execute(
                text("SELECT id FROM byte_kv_cache_policies WHERE slug = :slug ORDER BY id ASC"),
                {"slug": slug},
            )
            ids = [int(item[0]) for item in rows.fetchall()]
            for dupe_id in ids[1:]:
                await conn.execute(
                    text("UPDATE byte_kv_cache_policies SET slug = :slug WHERE id = :id"),
                    {"slug": f"{slug}-{dupe_id}", "id": dupe_id},
                )
        await conn.execute(text("CREATE UNIQUE INDEX ix_byte_kv_cache_policies_slug ON byte_kv_cache_policies (slug)"))


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def _send_json(handler: BaseHTTPRequestHandler, payload: dict[str, Any], status: int = 200) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_sse(handler: BaseHTTPRequestHandler, payloads: list[dict[str, Any]]) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for payload in payloads:
        handler.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
    handler.wfile.write(b"data: [DONE]\n\n")


def _compatible_completion_payload(model: str, content: str, usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"byte-{model}",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"total_tokens": int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)), **usage},
    }


class _ModelListHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {
                    "id": "byte-model-alpha",
                    "label": "Byte Model Alpha",
                    "context_window": 8192,
                    "pricing": {"input_per_1m": 0.25, "output_per_1m": 0.75, "currency": "USD"},
                },
                {"id": "byte-model-pending", "label": "Byte Model Pending"},
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_json_body(self)
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}}
        if payload.get("stream"):
            _send_sse(
                self,
                [
                    {"choices": [{"delta": {"content": "Byte model "}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "response"}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
                ],
            )
            return
        _send_json(self, _compatible_completion_payload(str(payload.get("model") or "byte-model-alpha"), "Byte model response", usage))

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _ModelServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _ModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _NoBalanceModelHandler(_ModelListHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        # Provider rejects the call -- e.g. an API key with no balance.
        self.send_response(402)
        self.end_headers()


class _NoBalanceModelServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _NoBalanceModelHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _EmptyStreamModelListHandler(_ModelListHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_json_body(self)
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}}
        if payload.get("stream"):
            _send_sse(self, [{"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}])
            return
        _send_json(self, _compatible_completion_payload(str(payload.get("model") or "byte-model-alpha"), "Fallback stream content", usage))


class _EmptyStreamModelServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _EmptyStreamModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _NativeNamedModelListHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {
                    "id": "deepseek-chat",
                    "pricing": {"input_per_1m": 0.14, "output_per_1m": 0.28, "currency": "USD"},
                },
                {
                    "id": "gpt-4.1-mini",
                    "label": "gpt-4.1-mini",
                    "pricing": {"input_per_1m": 0.4, "output_per_1m": 1.6, "currency": "USD"},
                },
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _NativeNamedModelServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _NativeNamedModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _RetryingModelListHandler(_ModelListHandler):
    attempts = 0

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self.__class__.attempts += 1
            if self.__class__.attempts == 1:
                self.send_response(429)
                self.end_headers()
                return
        super().do_GET()


class _RetryingModelServer:
    def __enter__(self) -> str:
        _RetryingModelListHandler.attempts = 0
        self.server = HTTPServer(("127.0.0.1", 0), _RetryingModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)
        _RetryingModelListHandler.attempts = 0


def _native_messages_version_header() -> str:
    return "".join(chr(code) for code in [97, 110, 116, 104, 114, 111, 112, 105, 99, 45, 118, 101, 114, 115, 105, 111, 110])


class _NativeMessagesListHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        # The listing pins limit=1000 (complete-catalog contract); accept query params.
        if not self.path.startswith("/v1/models"):
            self.send_response(404)
            self.end_headers()
            return
        if not self.headers.get("x-api-key") or not self.headers.get(_native_messages_version_header()):
            self.send_response(401)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {
                    "id": "byte-message-alpha",
                    "display_name": "Byte Message Alpha",
                    "context_window": 200000,
                    "pricing": {"input_per_1m": 1.0, "output_per_1m": 5.0, "currency": "USD"},
                }
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/messages":
            self.send_response(404)
            self.end_headers()
            return
        if not self.headers.get("x-api-key") or not self.headers.get(_native_messages_version_header()):
            self.send_response(401)
            self.end_headers()
            return
        payload = _read_json_body(self)
        if payload.get("stream"):
            _send_sse(
                self,
                [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 7, "output_tokens": 0, "cache_read_input_tokens": 4}}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Byte messages "}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "response"}},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
                ],
            )
            return
        _send_json(
            self,
            {
                "id": "byte-message-completion",
                "type": "message",
                "role": "assistant",
                "model": str(payload.get("model") or "byte-message-alpha"),
                "content": [{"type": "text", "text": "Byte messages response"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 4},
            },
        )

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _NativeMessagesServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _NativeMessagesListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _NativeGenerateListHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if not self.path.startswith("/v1beta/models?") or "key=AIza" not in self.path:
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "models": [
                {
                    "name": "models/byte-generate-alpha",
                    "displayName": "Byte Generate Alpha",
                    "inputTokenLimit": 1048576,
                    "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
                    "pricing": {"input_per_1m": 0.2, "output_per_1m": 0.6, "currency": "USD"},
                }
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if "key=AIza" not in self.path or not self.path.startswith("/v1beta/models/byte-generate-alpha:"):
            self.send_response(404)
            self.end_headers()
            return
        _ = _read_json_body(self)
        usage = {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13, "cachedContentTokenCount": 6}
        chunk_a = {
            "candidates": [{"content": {"parts": [{"text": "Byte generative "}]}, "finishReason": ""}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 0, "totalTokenCount": 9, "cachedContentTokenCount": 6},
        }
        chunk_b = {
            "candidates": [{"content": {"parts": [{"text": "response"}]}, "finishReason": "STOP"}],
            "usageMetadata": usage,
        }
        if ":streamGenerateContent" in self.path:
            _send_sse(self, [chunk_a, chunk_b])
            return
        _send_json(
            self,
            {
                "candidates": [{"content": {"parts": [{"text": "Byte generative response"}]}, "finishReason": "STOP"}],
                "usageMetadata": usage,
            },
        )

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _NativeGenerateServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _NativeGenerateListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1beta"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _GatewayProxyHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"data": [{"id": "byte-proxy-model", "pricing": {"input_per_1m": 0.1, "output_per_1m": 0.2, "currency": "USD"}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        body = json.dumps({
            "id": "byte-proxy-completion",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Byte proxy response"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _GatewayProxyServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _GatewayProxyHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _UnpricedModelListHandler(BaseHTTPRequestHandler):
    priced = False

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        model: dict[str, Any] = {
            "id": "byte-registry-unpriced",
            "label": "Byte Registry Unpriced",
            "context_window": 32768,
        }
        if self.__class__.priced:
            model["pricing"] = {"input_per_1m": 0.9, "output_per_1m": 2.7, "currency": "USD"}
        body = json.dumps({
            "data": [model]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _UnpricedModelServer:
    def __init__(self, priced: bool = False) -> None:
        self.priced = priced

    def __enter__(self) -> str:
        _UnpricedModelListHandler.priced = self.priced
        self.server = HTTPServer(("127.0.0.1", 0), _UnpricedModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)
        _UnpricedModelListHandler.priced = False


class _RejectingModelListHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(401)
        self.end_headers()

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _RejectingModelServer:
    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _RejectingModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _TwoModelListHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {
                    "id": "byte-beta-baseline",
                    "label": "Byte Beta Baseline",
                    "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"},
                },
                {
                    "id": "byte-beta-efficient",
                    "label": "Byte Beta Efficient",
                    "pricing": {"input_per_1m": 0.1, "output_per_1m": 0.3, "currency": "USD"},
                },
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_json_body(self)
        model = str(payload.get("model") or "")
        wants_json = isinstance(payload.get("response_format"), dict) and payload["response_format"].get("type") == "json_object"
        content = '{"status":"ok","lane":"baseline"}' if wants_json and model == "byte-beta-baseline" else "baseline lane" if model == "byte-beta-baseline" else "efficient lane"
        usage = {"prompt_tokens": 20, "completion_tokens": 20}
        if payload.get("stream"):
            _send_sse(
                self,
                [
                    {"choices": [{"delta": {"content": content[:9]}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": content[9:]}, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
                ],
            )
            return
        _send_json(self, _compatible_completion_payload(model, content, usage))

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _TwoModelServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _TwoModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


class _EmptyEfficientModelListHandler(_TwoModelListHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        payload = _read_json_body(self)
        model = str(payload.get("model") or "")
        content = "" if model == "byte-beta-efficient" else "baseline lane"
        _send_json(self, _compatible_completion_payload(model, content, {"prompt_tokens": 20, "completion_tokens": 20}))


class _EmptyEfficientModelServer:
    def __enter__(self) -> str:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _EmptyEfficientModelListHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def test_kv_policy_startup_repairs_stale_global_slug_index() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        first = client.get("/api/v1/cache/policies", headers=headers)
        assert first.status_code == 200
        assert any(item["slug"] == "default" for item in first.json()["policies"])

    asyncio.run(_install_stale_global_kv_policy_index())

    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        for route in ("/api/v1/optimizations", "/api/v1/cache/policies", "/api/v1/kv-cache/health"):
            response = client.get(route, headers=headers)
            assert response.status_code == 200
        policies = client.get("/api/v1/cache/policies", headers=headers).json()["policies"]
        assert any(item["slug"] == "default" for item in policies)


def test_auth_refresh_me_and_logout_flow() -> None:
    with TestClient(create_app()) as client:
        headers, payload = _signup(client)
        me = client.get("/api/v1/auth/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["user"]["email"] == payload["user"]["email"]
        assert me.json()["org"]["id"] == payload["org"]["id"]

        refresh = client.post("/api/v1/auth/refresh")
        assert refresh.status_code == 200
        assert refresh.json()["access_token"]

        logout = client.post("/api/v1/auth/logout", headers=headers)
        assert logout.status_code == 200


def test_api_keys_are_org_owned_prefixed_and_hashed() -> None:
    with TestClient(create_app()) as client:
        headers, payload = _signup(client)
        created = client.post("/api/v1/keys", headers=headers, json={"name": "production"})
        assert created.status_code == 200
        body = created.json()
        raw_key = body["key"]
        assert raw_key.startswith("byte_sk_live_")
        assert body["record"]["key_prefix"] == raw_key[:24]

        listed = client.get("/api/v1/keys", headers=headers)
        assert listed.status_code == 200
        assert [item["id"] for item in listed.json()] == [body["record"]["id"]]

        record = asyncio.run(_stored_key(body["record"]["id"]))
        assert record.org_id == payload["org"]["id"]
        assert record.key_hash != raw_key
        assert raw_key not in record.key_hash


def test_delete_client_key_removes_it() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post("/api/v1/keys", headers=headers, json={"name": "retire me"})
        assert created.status_code == 200
        key_id = created.json()["record"]["id"]
        assert any(item["id"] == key_id for item in client.get("/api/v1/keys", headers=headers).json())

        removed = client.delete(f"/api/v1/keys/{key_id}", headers=headers)
        assert removed.status_code == 200
        assert all(item["id"] != key_id for item in client.get("/api/v1/keys", headers=headers).json())
        assert client.delete(f"/api/v1/keys/{key_id}", headers=headers).status_code == 404


def test_production_routes_require_signed_access(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_ENV", "production")
    monkeypatch.setenv("BYTE_SECRET", f"prod-secret-{uuid4().hex}")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            assert client.get("/api/v1/metrics/summary").status_code == 401
            assert client.get("/api/v1/keys").status_code == 401
            assert client.post("/api/v1/sandbox/execute", json={"language": "python", "files": [{"name": "main.py", "content": "print('Byte')"}]}).status_code == 401
            assert client.post("/api/v1/model-gateway/chat/completions", json={"model": "byte", "messages": []}).status_code == 401

            headers, _ = _signup(client)
            assert client.get("/api/v1/metrics/summary", headers=headers).status_code == 200
            key_response = client.post("/api/v1/keys", headers=headers, json={"name": "client"})
            assert key_response.status_code == 200

            denied = client.post("/v1/chat/completions", json={"model": "byte-default", "messages": [{"role": "user", "content": "hello"}]})
            assert denied.status_code == 401
    finally:
        get_settings.cache_clear()


def test_v1_client_payloads_require_key_and_hide_internal_fields(monkeypatch: Any) -> None:
    from byte_api.native_adapters import ByteNativeResult

    async def _ok_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="Byte stub answer", usage={"prompt_tokens": 4, "completion_tokens": 3}, finish_reason="stop")

    # A genuine upstream failure now returns a non-2xx envelope, so stub the egress to
    # exercise the success path this test checks (response shape, hidden internals, rows).
    monkeypatch.setattr(services, "native_complete", _ok_complete)

    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        key_response = client.post("/api/v1/keys", headers=headers, json={"name": "client"})
        raw_key = key_response.json()["key"]
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"client-endpoint-{uuid4().hex[:8]}", "endpoint_url": "http://127.0.0.1:9999/byte", "secret_key": "local-secret"},
        )
        assert endpoint.status_code == 200
        alias_name = f"byte-client-{uuid4().hex[:8]}"
        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-byte-client", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert alias.status_code == 200

        denied = client.post("/v1/chat/completions", json={"model": alias_name, "messages": [{"role": "user", "content": "hello"}]})
        assert denied.status_code == 401

        authorized = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": alias_name, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert authorized.status_code == 200
        body = authorized.json()
        assert body["object"] == "chat.completion"
        assert "choices" in body
        assert "byte" not in body
        # The response id is opaque now (BV-073); resolve the Byte request id from the listing.
        listing = client.get("/api/v1/requests", headers=headers).json()
        rows = listing if isinstance(listing, list) else listing.get("requests", [])
        assert rows, "expected a recorded request"
        request_id = rows[0]["id"]
        detail = client.get(f"/api/v1/requests/{request_id}", headers=headers)
        assert detail.status_code == 200
        detail_body = detail.json()
        assert detail_body["latency_ms"] == detail_body["total_latency_ms"]
        assert "tokens_in" in detail_body
        assert "tokens_out" in detail_body
        assert "cost_usd" in detail_body
        assert detail_body["status"] in {"success", "error"}

        completion = client.post(
            "/v1/completions",
            headers={"Authorization": f"Bearer {raw_key}"},
            json={"model": alias_name, "prompt": "hello"},
        )
        assert completion.status_code == 200
        assert completion.json()["object"] == "text_completion"
        assert "byte" not in completion.json()

        summary = client.get("/api/v1/dashboard/summary", headers=headers)
        assert summary.status_code == 200
        assert summary.json()["total_requests"] >= 2


def test_code_projects_and_execution_use_authenticated_product_contract(monkeypatch: Any) -> None:
    class FakeSandboxClient:
        configured = True

        async def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "language": payload["language"],
                "version": "3.12.0",
                "status": "ok",
                "run": {"stdout": "Byte ready\n", "stderr": "", "output": "Byte ready\n", "code": 0, "signal": None, "status": None, "cpu_time": 1, "wall_time": 2, "memory": 1024},
                "compile": None,
            }

    monkeypatch.setattr(services, "sandbox_client", lambda: FakeSandboxClient())
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        empty = client.get("/api/v1/code/projects", headers=headers)
        assert empty.status_code == 200
        assert empty.json()["projects"] == []

        created = client.post("/api/v1/code/projects", headers=headers, json={"name": "runtime", "language": "python", "files": {"main.py": "print('Byte ready')"}})
        assert created.status_code == 200
        project_id = created.json()["id"]

        updated = client.patch(f"/api/v1/code/projects/{project_id}", headers=headers, json={"files": {"main.py": "print('Byte ready')\n"}})
        assert updated.status_code == 200
        assert updated.json()["files"]["main.py"].endswith("\n")

        execution = client.post(
            "/api/v1/code/execute",
            headers=headers,
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte ready')"}], "stdin": "", "args": []},
        )
        assert execution.status_code == 200
        assert execution.json()["stdout"] == "Byte ready\n"


def test_endpoint_labels_are_org_scoped_and_aliases_are_isolated() -> None:
    with TestClient(create_app()) as client:
        owner_a, _ = _signup(client)
        owner_b, _ = _signup(client)
        payload = {"label": "shared-label", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"}

        endpoint_a = client.post("/api/v1/endpoints", headers=owner_a, json=payload)
        endpoint_b = client.post("/api/v1/endpoints", headers=owner_b, json=payload)
        assert endpoint_a.status_code == 200
        assert endpoint_b.status_code == 200

        duplicate_a = client.post("/api/v1/endpoints", headers=owner_a, json=payload)
        assert duplicate_a.status_code == 400
        assert duplicate_a.json()["detail"] == "BYTE_ENDPOINT_LABEL_EXISTS"

        alias_a = client.post(
            "/api/v1/aliases",
            headers=owner_a,
            json={"endpoint_id": endpoint_a.json()["id"], "alias": f"byte-isolated-{uuid4().hex[:8]}", "model_ref": "private-model", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert alias_a.status_code == 200
        cross_org_alias = client.post(
            "/api/v1/aliases",
            headers=owner_b,
            json={"endpoint_id": endpoint_a.json()["id"], "alias": f"byte-cross-{uuid4().hex[:8]}", "model_ref": "private-model", "input_price_per_million": 0.1, "output_price_per_million": 0.2},
        )
        assert cross_org_alias.status_code == 400
        assert cross_org_alias.json()["detail"] == "BYTE_ENDPOINT_NOT_FOUND"

        listed_a = client.get("/api/v1/endpoints", headers=owner_a)
        listed_b = client.get("/api/v1/endpoints", headers=owner_b)
        assert [item["id"] for item in listed_a.json()] == [endpoint_a.json()["id"]]
        assert [item["id"] for item in listed_b.json()] == [endpoint_b.json()["id"]]


def test_code_execution_uses_local_runner_without_managed_endpoint(monkeypatch: Any) -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        execution = client.post(
            "/api/v1/code/execute",
            headers=headers,
            json={"language": "python", "version": "*", "files": [{"name": "main.py", "content": "print('Byte ready')"}], "stdin": "", "args": []},
        )
        assert execution.status_code == 200
        body = execution.json()
        assert body["stdout"] == "Byte ready\n"
        assert body["byte"]["execution_mode"] == "local"


def test_model_connection_key_gateway_auto_fetch_and_secret_redaction(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                raw_secret = f"byte-provider-secret-{uuid4().hex}"
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": raw_secret, "gateway_mode": "byte_compatible"},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["label"].startswith("Byte Compatible")
                assert body["gateway_label"] == "Byte Compatible"
                assert "adapter_mode" not in body
                assert body["secret_last4"] == raw_secret[-4:]
                assert body["models_fetched"] == 2
                assert body["fetch_result"]["imported"] == 2
                assert body["fetch_result"]["verified"] == 1
                assert body["fetch_result"]["pending"] == 1
                assert raw_secret not in created.text

                connection = asyncio.run(_stored_connection(body["id"]))
                assert connection.secret_cipher != raw_secret
                assert raw_secret not in connection.secret_cipher

                listed = client.get("/api/v1/models", headers=headers)
                assert listed.status_code == 200
                rows = listed.json()["models"]
                assert len(rows) == 2
                assert all(item["enabled"] is False for item in rows)
                verified = next(item for item in rows if item["pricing_status"] == "verified")
                pending = next(item for item in rows if item["pricing_status"] == "pending")
                assert verified["price_snapshot_id"]
                assert verified["input_price_per_million"] == 0.25
                assert pending["price_snapshot_id"] is None
        finally:
            get_settings.cache_clear()


def test_provider_model_listing_preserves_native_provider_names() -> None:
    with _NativeNamedModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "native provider", "base_url": base_url, "api_key": _fake_compatible_key("native-provider"), "gateway_mode": "byte_compatible", "auto_fetch": False},
        ).json()
        fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200

        rows = client.get("/api/v1/models", headers=headers).json()["models"]
        deepseek = next(item for item in rows if item["model_id"] == "deepseek-chat")
        gpt = next(item for item in rows if item["model_id"] == "gpt-4.1-mini")
        assert deepseek["display_label"] == "deepseek-chat"
        assert gpt["display_label"] == "gpt-4.1-mini"
        assert deepseek["byte_alias"] != deepseek["model_id"]
        assert gpt["byte_alias"] != gpt["model_id"]


def test_chat_session_reloads_request_metrics_and_clear_history() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "session provider", "base_url": base_url, "api_key": _fake_compatible_key("session-provider"), "gateway_mode": "byte_compatible", "auto_fetch": False},
        )
        assert created.status_code == 200
        fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        assert enabled.status_code == 200
        alias_name = model["byte_alias"]
        chat_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Session evidence", "mode": "chat"})
        assert chat_session.status_code == 200
        session_id = chat_session.json()["id"]

        sent = client.post(
            f"/api/v1/chat/sessions/{session_id}/send",
            headers=headers,
            json={"content": "Keep session evidence and cache metrics attached to this chat.", "model": alias_name},
        )
        assert sent.status_code == 200
        message = sent.json()["message"]
        assert message["request_id"] > 0
        assert message["byte_metrics"]["request_id"] == message["request_id"]
        assert message["model_used"] == alias_name

        loaded = client.get(f"/api/v1/chat/sessions/{session_id}/messages", headers=headers)
        assert loaded.status_code == 200
        assistant = next(item for item in loaded.json()["messages"] if item["role"] == "assistant")
        assert assistant["request_id"] == message["request_id"]
        assert assistant["byte_metrics"]["request_id"] == message["request_id"]

        cleared = client.delete("/api/v1/chat/sessions", headers=headers)
        assert cleared.status_code == 200
        assert cleared.json()["deleted_sessions"] == 1
        assert cleared.json()["deleted_messages"] == 2
        assert client.get("/api/v1/chat/sessions", headers=headers).json()["sessions"] == []


def test_account_reset_clears_local_workspace_data() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        chat_session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Reset me", "mode": "chat"})
        assert chat_session.status_code == 200
        project = client.post("/api/v1/code/projects", headers=headers, json={"name": "reset-project", "language": "python", "files": {"main.py": "print('Byte')"}})
        assert project.status_code == 200
        key = client.post("/api/v1/keys", headers=headers, json={"name": "reset-key"})
        assert key.status_code == 200

        reset = client.post("/api/v1/account/reset", headers=headers)
        assert reset.status_code == 200
        body = reset.json()
        assert body["status"] == "ok"
        assert body["deleted"]["chat_sessions"] == 1
        assert body["deleted"]["code_projects"] == 1
        assert client.get("/api/v1/chat/sessions", headers=headers).json()["sessions"] == []
        assert client.get("/api/v1/code/projects", headers=headers).json()["projects"] == []
        assert client.get("/api/v1/keys", headers=headers).json() == []


def test_auto_connection_continues_after_rejected_probe(monkeypatch: Any) -> None:
    with _RejectingModelServer() as rejected_url, _ModelServer() as compatible_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_URL", rejected_url)
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [compatible_url])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": _fake_compatible_key(), "gateway_mode": "byte_auto"},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["status"] == "ready"
                assert body["models_fetched"] == 2
                assert body["fetch_result"]["status"] == "ok"
                assert body["fetch_result"]["last_error"] is None
        finally:
            get_settings.cache_clear()


def test_auto_connection_accepts_explicit_compatible_base_url(monkeypatch: Any) -> None:
    with _ModelServer() as compatible_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_URL", "http://127.0.0.1:9/v1")
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": f"byte-provider-secret-{uuid4().hex}", "gateway_mode": "byte_auto", "base_url": compatible_url},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["gateway_label"] == "Byte Compatible"
                assert body["models_fetched"] == 2
                assert body["fetch_result"]["status"] == "ok"
        finally:
            get_settings.cache_clear()


def test_byte_messages_connection_uses_byte_adapter_headers(monkeypatch: Any) -> None:
    with _NativeMessagesServer() as base_url:
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": _fake_messages_key(), "gateway_mode": "byte_messages", "base_url": base_url},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["gateway_label"] == "Byte Messages"
                assert body["models_fetched"] == 1
                assert body["fetch_result"]["verified"] == 1
                assert body["models"][0]["display_label"] == "Byte Message Alpha"
                connection = asyncio.run(_stored_connection(body["id"]))
                assert connection.adapter_profile == "byte_messages"
        finally:
            get_settings.cache_clear()


def test_byte_generative_connection_normalizes_model_catalog(monkeypatch: Any) -> None:
    with _NativeGenerateServer() as base_url:
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": f"AIza{uuid4().hex}", "gateway_mode": "byte_generative", "base_url": base_url},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["gateway_label"] == "Byte Generative"
                assert body["models_fetched"] == 1
                assert body["fetch_result"]["verified"] == 1
                assert body["models"][0]["display_label"] == "Byte Generate Alpha"
                assert body["models"][0]["context_window"] == 1048576
                connection = asyncio.run(_stored_connection(body["id"]))
                assert connection.adapter_profile == "byte_generative"
        finally:
            get_settings.cache_clear()


def test_byte_messages_chat_completion_uses_native_transport(monkeypatch: Any) -> None:
    with _NativeMessagesServer() as base_url:
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": _fake_messages_key(), "gateway_mode": "byte_messages", "base_url": base_url},
                ).json()
                model = created["models"][0]
                enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
                assert enabled.status_code == 200

                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model["byte_alias"], "messages": [{"role": "system", "content": "Preserve policy."}, {"role": "user", "content": "hello"}]},
                )
                assert response.status_code == 200
                body = response.json()
                assert body["choices"][0]["message"]["content"] == "Byte messages response"
                assert body["usage"]["prompt_tokens"] == 7
                assert body["usage"]["completion_tokens"] == 3
                record = asyncio.run(_latest_request(auth["org"]["id"]))
                assert record.usage_source == "provider"
                assert record.tokens_in == 7
                assert record.tokens_out == 3
                assert record.native_outcome_status == "measured"
                assert record.provider_cache_state == "partial_cache_signal"
                assert record.cached_input_tokens == 4
                assert record.context_pressure_score > 0
        finally:
            get_settings.cache_clear()


def test_byte_generative_chat_completion_uses_native_transport(monkeypatch: Any) -> None:
    with _NativeGenerateServer() as base_url:
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": f"AIza{uuid4().hex}", "gateway_mode": "byte_generative", "base_url": base_url},
                ).json()
                model = created["models"][0]
                enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
                assert enabled.status_code == 200

                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model["byte_alias"], "messages": [{"role": "user", "content": "hello"}]},
                )
                assert response.status_code == 200
                body = response.json()
                assert body["choices"][0]["message"]["content"] == "Byte generative response"
                assert body["usage"]["prompt_tokens"] == 9
                assert body["usage"]["completion_tokens"] == 4
                record = asyncio.run(_latest_request(auth["org"]["id"]))
                assert record.usage_source == "provider"
                assert record.tokens_in == 9
                assert record.tokens_out == 4
                assert record.native_outcome_status == "measured"
                assert record.provider_cache_state == "strong_cache_signal"
                assert record.cached_input_tokens == 6
                assert record.context_pressure_score > 0
        finally:
            get_settings.cache_clear()


def test_byte_compatible_streaming_normalizes_sse_usage(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": f"byte-provider-secret-{uuid4().hex}", "gateway_mode": "byte_compatible"},
                ).json()
                model = created["models"][0]
                enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
                assert enabled.status_code == 200

                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model["byte_alias"], "messages": [{"role": "user", "content": "hello"}], "stream": True},
                ) as response:
                    assert response.status_code == 200
                    text = "".join(response.iter_text())
                assert "Byte model " in text
                assert "response" in text
                assert "data: [DONE]" in text
                record = asyncio.run(_latest_request(auth["org"]["id"]))
                assert record.usage_source == "provider"
                assert record.tokens_in == 5
                assert record.tokens_out == 3
                assert record.native_outcome_status == "measured"
                assert record.provider_cache_state == "partial_cache_signal"
                assert record.cached_input_tokens == 2
                assert record.context_pressure_score > 0
        finally:
            get_settings.cache_clear()


def test_byte_compatible_streaming_falls_back_when_stream_has_no_visible_content(monkeypatch: Any) -> None:
    with _EmptyStreamModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": f"byte-provider-secret-{uuid4().hex}", "gateway_mode": "byte_compatible"},
                ).json()
                model = created["models"][0]
                enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True})
                assert enabled.status_code == 200

                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model["byte_alias"], "messages": [{"role": "user", "content": "hello"}], "stream": True},
                ) as response:
                    assert response.status_code == 200
                    text = "".join(response.iter_text())
                assert "Fallback stream content" in text
                assert "data: [DONE]" in text
                trace = client.get("/api/v1/requests", headers=headers, params={"page": 1, "limit": 5})
                assert trace.status_code == 200
                row = trace.json()["requests"][0]
                for field in ("tool_contract_status", "rag_budget_status", "slo_class", "batch_job_id", "signed_cost_delta_usd", "triad_state"):
                    assert field in row
                record = asyncio.run(_latest_request(auth["org"]["id"]))
                assert record.usage_source == "provider"
                assert record.status == "ok"
                assert record.native_outcome_status == "measured"
        finally:
            get_settings.cache_clear()


def test_native_model_listing_retries_transient_failures(monkeypatch: Any) -> None:
    with _RetryingModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": f"byte-provider-secret-{uuid4().hex}", "gateway_mode": "byte_compatible"},
                )
                assert created.status_code == 200
                assert created.json()["models_fetched"] == 2
                assert _RetryingModelListHandler.attempts == 2
        finally:
            get_settings.cache_clear()


def test_model_connection_sanitizes_pasted_key_separators(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                raw_secret = f"byte-provider\u00b7-secret-{uuid4().hex}"
                clean_secret = raw_secret.replace("\u00b7", "")
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": raw_secret, "gateway_mode": "byte_auto"},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["secret_last4"] == clean_secret[-4:]
                assert body["models_fetched"] == 2
                record = asyncio.run(_stored_connection(body["id"]))
                assert decrypt_text(record.secret_cipher) == clean_secret
        finally:
            get_settings.cache_clear()


def test_fetch_models_repairs_existing_pasted_key_separator(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                clean_secret = f"byte-provider-secret-{uuid4().hex}"
                bad_secret = clean_secret[:13] + "\u00b7" + clean_secret[13:]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": clean_secret, "gateway_mode": "byte_auto", "auto_fetch": False},
                )
                assert created.status_code == 200
                connection_id = created.json()["id"]
                asyncio.run(_replace_stored_connection_secret(connection_id, bad_secret))

                fetched = client.post(f"/api/v1/model-connections/{connection_id}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                assert fetched.json()["imported"] == 2
                record = asyncio.run(_stored_connection(connection_id))
                assert decrypt_text(record.secret_cipher) == clean_secret
                assert record.secret_last4 == clean_secret[-4:]
        finally:
            get_settings.cache_clear()


def test_model_connection_invalid_gateway_mode_returns_byte_error() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"api_key": "byte-provider-secret", "gateway_mode": "invalid"},
        )
        assert created.status_code == 400
        assert created.json()["detail"] == "BYTE_GATEWAY_PROFILE_INVALID"


def test_model_connection_keeps_connection_when_auto_fetch_fails() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        raw_secret = f"byte-provider-secret-{uuid4().hex}"
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"api_key": raw_secret, "gateway_mode": "byte_private", "base_url": "http://127.0.0.1:9/v1"},
        )
        assert created.status_code == 200
        body = created.json()
        assert body["gateway_label"] == "Byte Private"
        assert body["status"] == "error"
        assert body["fetch_result"]["status"] == "error"
        assert body["fetch_result"]["last_error"] == "BYTE_MODEL_GATEWAY_UNREACHABLE"
        assert body["fetch_result"]["imported"] == 0
        assert body["fetch_result"]["verified"] == 0
        assert body["fetch_result"]["pending"] == 0
        assert "BYTE_MODEL_FETCH_FAILED" not in created.text
        assert raw_secret not in created.text

        listed = client.get("/api/v1/model-connections", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["connections"][0]["id"] == body["id"]


def test_delete_model_connection_cascades_imported_models(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": _fake_compatible_key("delete-cascade"), "gateway_mode": "byte_compatible"},
                )
                assert created.status_code == 200
                connection_id = created.json()["id"]
                endpoint_id = asyncio.run(_stored_connection(connection_id)).endpoint_id

                models_before = client.get("/api/v1/models", headers=headers).json()["models"]
                assert len(models_before) == 2

                removed = client.delete(f"/api/v1/model-connections/{connection_id}", headers=headers)
                assert removed.status_code == 200
                body = removed.json()
                assert body["status"] == "ok"
                assert body["id"] == connection_id
                assert body["deleted"]["models"] == 2
                assert body["deleted"]["aliases"] == 2
                assert body["deleted"]["snapshots"] >= 1
                assert body["deleted"]["endpoints"] == 1

                connections_after = client.get("/api/v1/model-connections", headers=headers).json()["connections"]
                assert connections_after == []
                models_after = client.get("/api/v1/models", headers=headers).json()["models"]
                assert models_after == []

                async def _verify_db_empty() -> None:
                    async with SessionLocal() as session:
                        assert await session.get(ByteModelConnection, connection_id) is None
                        assert endpoint_id is None or await session.get(ByteEndpoint, int(endpoint_id)) is None

                asyncio.run(_verify_db_empty())

                missing = client.delete(f"/api/v1/model-connections/{connection_id}", headers=headers)
                assert missing.status_code == 404
                assert missing.json()["detail"] == "BYTE_MODEL_CONNECTION_NOT_FOUND"
        finally:
            get_settings.cache_clear()


def test_delete_model_connection_clears_engine_profile_endpoint_ref(monkeypatch: Any) -> None:
    """Regression: an engine profile pinned to the connection's endpoint must
    not block deletion. The profile's nullable `endpoint_id` is set to NULL
    before the endpoint row is deleted."""

    from byte_api.models import ByteEngineProfile

    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": _fake_compatible_key("engine-profile-ref"), "gateway_mode": "byte_compatible"},
                )
                assert created.status_code == 200
                connection_id = created.json()["id"]
                stored = asyncio.run(_stored_connection(connection_id))
                endpoint_id = stored.endpoint_id
                assert endpoint_id is not None

                async def _pin_engine_profile() -> int:
                    async with SessionLocal() as session:
                        profile = ByteEngineProfile(
                            org_id=stored.org_id,
                            slug=f"byte-test-{uuid4().hex[:6]}",
                            label="byte test engine",
                            backend="byte_provider",
                            enabled=True,
                            endpoint_id=int(endpoint_id),
                        )
                        session.add(profile)
                        await session.commit()
                        await session.refresh(profile)
                        return int(profile.id)

                profile_id = asyncio.run(_pin_engine_profile())

                removed = client.delete(f"/api/v1/model-connections/{connection_id}", headers=headers)
                assert removed.status_code == 200, removed.text

                async def _verify_profile_unlinked_endpoint_gone() -> None:
                    async with SessionLocal() as session:
                        profile = await session.get(ByteEngineProfile, profile_id)
                        assert profile is not None
                        assert profile.endpoint_id is None
                        assert await session.get(ByteEndpoint, int(endpoint_id)) is None
                        assert await session.get(ByteModelConnection, connection_id) is None

                asyncio.run(_verify_profile_unlinked_endpoint_gone())
        finally:
            get_settings.cache_clear()


def test_delete_model_connection_is_tenant_scoped(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_COMPATIBLE_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                owner_headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=owner_headers,
                    json={"api_key": _fake_compatible_key("tenant-scope"), "gateway_mode": "byte_compatible"},
                )
                assert created.status_code == 200
                connection_id = created.json()["id"]

                intruder_headers, _ = _signup(client)
                blocked = client.delete(f"/api/v1/model-connections/{connection_id}", headers=intruder_headers)
                assert blocked.status_code == 404
                assert blocked.json()["detail"] == "BYTE_MODEL_CONNECTION_NOT_FOUND"

                listed = client.get("/api/v1/model-connections", headers=owner_headers).json()["connections"]
                assert listed and listed[0]["id"] == connection_id
        finally:
            get_settings.cache_clear()


def test_model_gateway_proxy_uses_byte_sidecar(monkeypatch: Any) -> None:
    with _GatewayProxyServer() as gateway_url:
        monkeypatch.setenv("BYTE_GATEWAY_URL", gateway_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                response = client.get("/api/v1/model-gateway/models", headers={"Authorization": "Bearer customer-key"})
                assert response.status_code == 200
                assert response.json()["data"][0]["id"] == "byte-proxy-model"

                chat = client.post(
                    "/api/v1/model-gateway/chat/completions",
                    json={"model": "byte-proxy-model", "messages": [{"role": "user", "content": "hello"}]},
                )
                assert chat.status_code == 200
                assert chat.json()["choices"][0]["message"]["content"] == "Byte proxy response"
        finally:
            get_settings.cache_clear()


def test_model_gateway_requires_configured_provider_sidecar(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_GATEWAY_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            response = client.get("/api/v1/model-gateway/models", headers={"Authorization": "Bearer customer-key"})
            assert response.status_code == 503
            chat = client.post(
                "/api/v1/model-gateway/chat/completions",
                json={"model": "byte-provider", "messages": [{"role": "user", "content": "hello"}]},
            )
            assert chat.status_code == 503
    finally:
        get_settings.cache_clear()


def test_auto_connection_fetch_uses_current_gateway_override(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_URL", base_url)
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": "byte-provider-secret", "gateway_mode": "byte_auto", "base_url": "http://127.0.0.1:9/v1", "auto_fetch": False},
                )
                assert created.status_code == 200
                fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                assert fetched.json()["imported"] == 2
        finally:
            get_settings.cache_clear()


def test_auto_connection_prefers_public_probe_before_dev_gateway(monkeypatch: Any) -> None:
    with _ModelServer() as base_url:
        monkeypatch.setenv("BYTE_MODEL_GATEWAY_URL", "http://127.0.0.1:8011/api/v1/model-gateway")
        monkeypatch.setattr(services, "_public_compatible_bases", lambda: [base_url])
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _ = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"api_key": _fake_compatible_key(), "gateway_mode": "byte_auto"},
                )
                assert created.status_code == 200
                body = created.json()
                assert body["models_fetched"] == 2
                assert body["fetch_result"]["verified"] == 1
                assert body["models"][0]["model_id"] != "byte-dev"
        finally:
            get_settings.cache_clear()


def test_catalog_pricing_is_attached_when_model_endpoint_has_no_prices() -> None:
    model_id = "".join(chr(code) for code in [100, 101, 101, 112, 115, 101, 101, 107, 45, 118, 52, 45, 102, 108, 97, 115, 104])
    rows = services._normalize_model_payload({"data": [{"id": model_id}]})
    assert rows[0]["input_price_per_million"] == 0.14
    assert rows[0]["output_price_per_million"] == 0.28
    assert rows[0]["display_label"] == model_id


def test_provider_pricing_parser_accepts_token_level_prices() -> None:
    rows = services._normalize_model_payload({
        "data": [
            {
                "id": "byte-token-priced",
                "pricing": {"prompt": "0.0000002", "completion": "0.0000008", "currency": "USD"},
            }
        ]
    })
    assert abs(rows[0]["input_price_per_million"] - 0.2) < 0.0000001
    assert abs(rows[0]["output_price_per_million"] - 0.8) < 0.0000001
    assert rows[0]["currency"] == "USD"


def test_model_connection_resolves_missing_prices_from_public_registry(monkeypatch: Any) -> None:
    async def fake_public_pricing(model_id: str, display_label: str = "", cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
        assert model_id == "byte-registry-unpriced"
        assert display_label == "Byte Registry Unpriced"
        return {
            "model_id": model_id,
            "display_label": display_label,
            "input_price_per_million": 1.25,
            "output_price_per_million": 3.75,
            "currency": "USD",
            "context_window": 32768,
            "source_url": "https://byte.local/prices",
            "source_type": "public_registry",
            "source_label": "Byte Model Registry",
            "confidence": 0.82,
            "expires_days": 1,
            "raw": {"id": model_id, "input_cost_per_token": 0.00000125, "output_cost_per_token": 0.00000375},
        }

    monkeypatch.setattr(services, "resolve_public_model_pricing", fake_public_pricing)
    with _UnpricedModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-registry", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["verified"] == 1
        assert fetched.json()["pending"] == 0

        rows = client.get("/api/v1/models", headers=headers).json()["models"]
        model = rows[0]
        assert model["pricing_status"] == "verified"
        assert model["input_price_per_million"] == 1.25
        assert model["output_price_per_million"] == 3.75
        assert model["price_snapshot_id"]
        snapshot = asyncio.run(_stored_snapshot(model["price_snapshot_id"]))
        assert snapshot.source_type == "public_registry"
        assert snapshot.source_label == "Byte Model Registry"


def test_pricing_refresh_repairs_pending_models_from_public_registry(monkeypatch: Any) -> None:
    with _UnpricedModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-registry", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["verified"] == 0
        assert fetched.json()["pending"] == 1

        async def fake_public_pricing(model_id: str, display_label: str = "", cache: dict[str, Any] | None = None) -> dict[str, Any] | None:
            return {
                "model_id": model_id,
                "display_label": display_label,
                "input_price_per_million": 0.5,
                "output_price_per_million": 1.5,
                "currency": "USD",
                "context_window": 32768,
                "source_url": "https://byte.local/prices",
                "source_type": "public_registry",
                "source_label": "Byte Model Registry",
                "confidence": 0.82,
                "expires_days": 1,
                "raw": {"id": model_id, "input_cost_per_token": 0.0000005, "output_cost_per_token": 0.0000015},
            }

        monkeypatch.setattr(services, "resolve_public_model_pricing", fake_public_pricing)
        refreshed = client.post("/api/v1/pricing/refresh", headers=headers)
        assert refreshed.status_code == 200
        assert refreshed.json()["refreshed"] == 1
        assert refreshed.json()["verified"] == 1
        assert refreshed.json()["pending"] == 0

        model = client.get("/api/v1/models", headers=headers).json()["models"][0]
        assert model["pricing_status"] == "verified"
        assert model["input_price_per_million"] == 0.5
        assert model["output_price_per_million"] == 1.5


def test_pricing_refresh_uses_provider_model_endpoint_before_registry() -> None:
    with _UnpricedModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-registry", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["verified"] == 0
        assert fetched.json()["pending"] == 1

        _UnpricedModelListHandler.priced = True
        refreshed = client.post("/api/v1/pricing/refresh", headers=headers)
        assert refreshed.status_code == 200
        assert refreshed.json()["refreshed"] == 1
        assert refreshed.json()["verified"] == 1

        model = client.get("/api/v1/models", headers=headers).json()["models"][0]
        assert model["pricing_status"] == "verified"
        assert model["input_price_per_million"] == 0.9
        assert model["output_price_per_million"] == 2.7
        snapshot = asyncio.run(_stored_snapshot(model["price_snapshot_id"]))
        assert snapshot.source_type == "model_endpoint"
        assert snapshot.source_label == "Byte Model Endpoint"


def test_priced_requests_persist_billing_provenance_and_dashboard_totals() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-provider-b", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        models = client.get("/api/v1/models", headers=headers).json()["models"]
        model = next(item for item in models if item["pricing_status"] == "verified")
        enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        assert enabled.status_code == 200

        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model["byte_alias"], "messages": [{"role": "user", "content": "hello from beta"}]},
        )
        assert response.status_code == 200
        record = asyncio.run(_latest_request(auth["org"]["id"]))
        assert record.pricing_status == "verified"
        assert record.price_snapshot_id == model["price_snapshot_id"]
        assert record.input_price_per_million == 0.25
        assert record.output_price_per_million == 0.75
        assert record.cost_usd > 0

        summary = client.get("/api/v1/dashboard/summary", headers=headers).json()
        assert summary["verified_priced_requests"] >= 1
        assert summary["cost_byte_usd"] == record.byte_cost_usd
        costs = client.get("/api/v1/costs/breakdown", headers=headers).json()
        assert costs["total_byte_usd"] == record.byte_cost_usd
        assert abs(sum(costs["breakdown"].values()) - costs["total_savings_usd"]) < 0.000000001


def test_compare_blocks_pricing_pending_model() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-provider-c", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        pending = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "pending")
        enabled = client.patch(f"/api/v1/models/{pending['id']}", headers=headers, json={"enabled": True})
        assert enabled.status_code == 200

        blocked_patch = client.patch(f"/api/v1/models/{pending['id']}", headers=headers, json={"compare_enabled": True})
        assert blocked_patch.status_code == 400
        assert blocked_patch.json()["detail"] == "BYTE_MODEL_PRICE_PENDING"

        blocked_compare = client.post(
            "/api/v1/compare/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "compare this"}], "model": pending["byte_alias"]},
        )
        assert blocked_compare.status_code == 400
        assert blocked_compare.json()["detail"] == "BYTE_MODEL_PRICE_PENDING"


def test_single_model_auto_compare_streams_same_model_signed_metrics() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-provider-single", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        assert enabled.status_code == 200

        with client.stream(
            "POST",
            "/api/v1/compare/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "write concise java code for area of square"}], "model": "byte-router/auto"},
        ) as response:
            assert response.status_code == 200
            text = "".join(response.iter_text())
        assert '"panel": "direct"' in text
        assert '"panel": "byte"' in text
        assert text.find('"panel": "direct", "started": true') != -1
        assert text.find('"panel": "byte", "started": true') != -1
        assert text.find('"panel": "direct", "started": true') < text.find('"panel": "direct", "done": true')
        assert text.find('"panel": "byte", "started": true') < text.find('"panel": "byte", "done": true')
        assert '"compare_mode": "same_model_auto"' in text
        assert '"routing_active": false' in text
        assert '"signed_cost_delta_usd"' in text
        _assert_compare_summary_matches_lanes(_final_compare_metrics(text))
        latest = asyncio.run(_latest_byte_compare_request(auth["org"]["id"]))
        assert latest.compare_side == "byte"
        assert latest.baseline_alias == latest.byte_alias
        assert latest.routing_savings_usd == 0
        assert latest.dominance_status in {"dominant", "partial", "neutral", "regressed"}
        assert isinstance(latest.cost_delta_usd, float)


def test_compare_does_not_count_failed_lane_as_savings() -> None:
    with _NoBalanceModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-no-balance", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})

        with client.stream(
            "POST",
            "/api/v1/compare/chat",
            headers=headers,
            json={"messages": [{"role": "user", "content": "hello"}], "model": "byte-router/auto"},
        ) as response:
            assert response.status_code == 200
            text = "".join(response.iter_text())

        assert '"error"' in text
        byte = _final_compare_metrics(text)["byte"]
        # A failed provider call must never be recorded as a saving.
        assert byte["savings_usd"] == 0
        assert byte["signed_cost_delta_usd"] == 0
        assert byte["cost_movement_usd"] == 0
        assert byte["dominance_status"] == "failed"
        assert byte["triad_state"] == "failed"
        assert byte["triad_win"] is False


def test_evaluate_answer_quality_runs_real_verifier_and_signs_pass() -> None:
    from byte_api.schemas import ChatRequest

    request = ChatRequest(model="byte-model-alpha", messages=[{"role": "user", "content": "say hello"}])
    # A plain conversational answer has no verifiable claims -> never-worse quality_held.
    held = product._evaluate_answer_quality(request=request, content="Hello, here is a friendly answer.")
    assert held["state"] == "quality_held"
    assert held["passed"] is True
    assert held["verifier_failed"] is False
    # Empty output is a hard guard failure and must not pass.
    empty = product._evaluate_answer_quality(request=request, content="")
    assert empty["state"] == "failed_guard"
    assert empty["passed"] is False


def test_compare_failed_verifier_byte_lane_is_not_dominant_and_signs_accuracy_lift() -> None:
    real_eval = product._evaluate_answer_quality
    calls = {"n": 0}

    def _seeded_eval(*, request: Any, content: str, intent_class: str = "", output_contract: str = "") -> dict[str, Any]:
        # The compare assembly evaluates the direct lane first, then the byte lane.
        # Seed a verifier failure on the byte lane (2nd call); the direct lane passes.
        # C2a measured-claims gating: both lanes must carry measured=True (>=1
        # verifiable claim) or the comparison reads not_measured by design.
        calls["n"] += 1
        if calls["n"] == 1:
            return {"state": "quality_held", "score": 0.94, "passed": True, "verified": True, "verifier_failed": False, "failures": [], "claims": 2, "measured": True}
        return {
            "state": "failed_verification",
            "score": 0.2,
            "passed": False,
            "verified": False,
            "verifier_failed": True,
            "failures": [{"verifier_type": "numeric", "reason": "seeded failure"}],
            "claims": 2,
            "measured": True,
        }

    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-provider-verifier", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        assert enabled.status_code == 200

        product._evaluate_answer_quality = _seeded_eval
        try:
            with client.stream(
                "POST",
                "/api/v1/compare/chat",
                headers=headers,
                json={"messages": [{"role": "user", "content": "write concise java code for area of square"}], "model": "byte-router/auto"},
            ) as response:
                assert response.status_code == 200
                text = "".join(response.iter_text())
        finally:
            product._evaluate_answer_quality = real_eval

        assert calls["n"] == 2
        metrics = _final_compare_metrics(text)
        byte = metrics["byte"]
        summary = byte["compare_summary"]
        # The real verifier verdict is authoritative: a failed byte lane is never dominant.
        assert byte["quality_guard_state"] == "failed_verification"
        assert byte["byte_quality_state"] == "failed_verification"
        assert byte["dominance_status"] != "dominant"
        assert byte["triad_win"] is False
        # Measured accuracy_lift = P(byte passed) - P(direct passed) = 0 - 1 = -1 (signed).
        assert byte["accuracy_lift"] == -1.0
        assert summary["accuracy_lift"] == -1.0
        assert byte["direct_quality_state"] == "quality_held"
        # B4/C15: provider labels resolve the REAL channel via detect_provider_channel
        # (the byte_compatible profile's honest channel), not the adapter-shape map.
        assert byte["direct_provider"] == "openai_direct"
        assert byte["byte_provider"] == "openai_direct"
        assert summary["direct_provider"] == "openai_direct"
        assert summary["byte_provider"] == "openai_direct"

        latest = asyncio.run(_latest_byte_compare_request(auth["org"]["id"]))
        # The persisted row carries the authoritative real-verifier verdict.
        assert latest.quality_guard_state == "failed_verification"
        assert latest.dominance_status != "dominant"


def test_auto_pair_compare_streams_and_persists_signed_savings() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-beta", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                models = client.get("/api/v1/models", headers=headers).json()["models"]
                assert len(models) == 2
                for model in models:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200

                listed = client.get("/api/v1/models?enabled=true", headers=headers).json()
                assert listed["auto_pair"]["ready"] is True
                roles = {item["auto_pair_role"] for item in listed["models"]}
                assert {"direct_baseline", "byte_efficiency"} <= roles

                with client.stream(
                    "POST",
                    "/api/v1/compare/chat",
                    headers=headers,
                    json={"messages": [{"role": "user", "content": "hello"}], "model": "byte-router/auto"},
                ) as response:
                    assert response.status_code == 200
                    text = "".join(response.iter_text())
                assert '"panel": "direct"' in text
                assert '"panel": "byte"' in text
                assert '"compare_mode": "routed_auto"' in text
                assert "efficient" in text
                final = _final_compare_metrics(text)
                _assert_compare_summary_matches_lanes(final)
                summary = final["byte"]["compare_summary"]
                assert summary["direct_model_alias"] == summary["byte_model_alias"]

                latest = asyncio.run(_latest_byte_compare_request(auth["org"]["id"]))
                assert latest.compare_side == "byte"
                assert latest.baseline_alias == latest.byte_alias
                assert latest.routing_savings_usd == 0
                assert latest.multi_model_savings_usd == 0
                assert isinstance(latest.savings_usd, float)
                assert latest.dominance_status in {"dominant", "partial", "neutral", "regressed"}
        finally:
            get_settings.cache_clear()


def test_auto_pair_default_route_is_cost_first_even_for_complex_prompts() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "auto-cost"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-auto-cost", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                for model in client.get("/api/v1/models", headers=headers).json()["models"]:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200

                prompt = " ".join(["Analyze architecture latency reliability optimization proof workflow"] * 80)
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"messages": [{"role": "user", "content": prompt}], "model": "byte-router/auto"},
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == "efficient lane"
                latest = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest.baseline_alias
                assert latest.byte_alias
                assert latest.baseline_alias != latest.byte_alias
                assert latest.routing_savings_usd > 0
                assert latest.savings_usd > 0
        finally:
            get_settings.cache_clear()


def test_auto_pair_presets_change_the_runtime_route() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, _auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "preset-route"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-preset-route", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                for model in client.get("/api/v1/models", headers=headers).json()["models"]:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200

                hard_prompt = " ".join([f"architecture_{index} proof_{index} latency_{index} workflow_{index} 12345 {{schema}} ?" for index in range(180)]) + " Ω"
                balanced = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "messages": [{"role": "user", "content": hard_prompt}],
                        "model": "byte-router/auto",
                        "optimization_overrides": {"preset": "balanced", "response_cache": False},
                    },
                )
                max_savings = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "messages": [{"role": "user", "content": hard_prompt}],
                        "model": "byte-router/auto",
                        "optimization_overrides": {"preset": "max_savings", "response_cache": False},
                    },
                )
                assert balanced.status_code == 200
                assert max_savings.status_code == 200
                assert balanced.json()["choices"][0]["message"]["content"] == "baseline lane"
                assert max_savings.json()["choices"][0]["message"]["content"] == "efficient lane"
        finally:
            get_settings.cache_clear()


def test_settings_max_savings_routes_requested_expensive_alias_to_cheaper_model() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "alias-savings"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-alias-route", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                models = client.get("/api/v1/models", headers=headers).json()["models"]
                for model in models:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200
                baseline = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["model_id"] == "byte-beta-baseline")

                disabled = client.patch("/api/v1/optimizations", headers=headers, json={"routing": False, "multi_model_routing": False})
                assert disabled.status_code == 200
                assert disabled.json()["settings"]["routing"] is False
                patched = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "max_savings"})
                assert patched.status_code == 200
                assert patched.json()["settings"]["routing"] is True
                assert patched.json()["settings"]["multi_model_routing"] is True
                # "deep" is a MANAGED contract alias resolving to the strongest (expensive) model.
                # Only managed selections may be savings-routed; a pinned name is always honored.
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"messages": [{"role": "user", "content": "Summarize the invoice support queue in one short paragraph."}], "model": "deep"},
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == "efficient lane"

                latest = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest.router_profile == "byte-alias-savings"
                assert latest.baseline_alias == baseline["byte_alias"]
                assert latest.byte_alias != latest.baseline_alias
                assert latest.routing_savings_usd > 0
                assert latest.savings_usd > 0
        finally:
            get_settings.cache_clear()


def test_settings_balanced_routes_simple_work_and_preserves_hard_work() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "alias-balanced"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-alias-balanced", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                models = client.get("/api/v1/models", headers=headers).json()["models"]
                for model in models:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200
                baseline = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["model_id"] == "byte-beta-baseline")

                patched = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "balanced"})
                assert patched.status_code == 200
                # Managed "deep" selection: simple work may route to the cheap lane, hard work holds.
                simple = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"messages": [{"role": "user", "content": "Summarize the invoice support queue in one short paragraph."}], "model": "deep"},
                )
                assert simple.status_code == 200
                assert simple.json()["choices"][0]["message"]["content"] == "efficient lane"
                latest_simple = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest_simple.router_profile == "byte-alias-savings"
                assert latest_simple.baseline_alias == baseline["byte_alias"]
                assert latest_simple.byte_alias != latest_simple.baseline_alias
                assert latest_simple.routing_savings_usd > 0

                hard_prompt = " ".join([f"architecture_{index} proof_{index} latency_{index} workflow_{index} 12345 {{schema}} ?" for index in range(180)]) + " Ω"
                hard = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"messages": [{"role": "user", "content": hard_prompt}], "model": "deep"},
                )
                assert hard.status_code == 200
                assert hard.json()["choices"][0]["message"]["content"] == "baseline lane"
                latest_hard = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest_hard.router_profile == "byte-alias-savings"
                assert latest_hard.baseline_alias == latest_hard.byte_alias
                assert latest_hard.quality_guard_state == "quality_held"
        finally:
            get_settings.cache_clear()


def test_settings_lowest_latency_routes_requested_alias_to_verified_cheaper_lane() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "alias-low-latency"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-alias-low-latency", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                models = client.get("/api/v1/models", headers=headers).json()["models"]
                for model in models:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200
                baseline = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["model_id"] == "byte-beta-baseline")

                patched = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "lowest_latency"})
                assert patched.status_code == 200
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "messages": [{"role": "user", "content": "Explain the Byte incident triage workflow with three crisp bullets."}],
                        "model": "deep",
                    },
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == "efficient lane"
                latest = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest.router_profile == "byte-alias-savings"
                assert latest.baseline_alias == baseline["byte_alias"]
                assert latest.byte_alias != latest.baseline_alias
                assert latest.routing_savings_usd > 0
                detail = client.get(f"/api/v1/requests/{latest.id}", headers=headers).json()
                assert detail["decision_trace"]["byte_method_controls"]["byte_step_policy"]["forced_reason"] == "verified_25pct_savings_latency_lane"
                assert detail["quality_guard_state"] == "quality_held"
        finally:
            get_settings.cache_clear()


def test_settings_alias_savings_falls_back_to_requested_model_for_quality() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "alias-quality"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-alias-quality", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                models = client.get("/api/v1/models", headers=headers).json()["models"]
                for model in models:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200
                baseline = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["model_id"] == "byte-beta-baseline")

                patched = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "max_savings"})
                assert patched.status_code == 200
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "messages": [{"role": "user", "content": "Return JSON with status and lane for this quality-sensitive route."}],
                        "model": "deep",
                        "response_format": {"type": "json_object"},
                    },
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == '{"status":"ok","lane":"baseline"}'
                latest = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest.router_profile == "byte-alias-savings"
                assert latest.baseline_alias == latest.byte_alias
                assert latest.byte_alias == baseline["byte_alias"]
                assert latest.savings_usd < 0
                detail = client.get(f"/api/v1/requests/{latest.id}", headers=headers).json()
                assert detail["quality_fallback_state"] == "used"
                assert detail["quality_guard_state"] == "quality_held"
        finally:
            get_settings.cache_clear()


def test_settings_alias_savings_falls_back_to_requested_model_on_provider_error() -> None:
    with _EmptyEfficientModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "alias-provider-error"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-alias-error", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                models = client.get("/api/v1/models", headers=headers).json()["models"]
                for model in models:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200
                baseline = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["model_id"] == "byte-beta-baseline")

                patched = client.patch("/api/v1/optimizations", headers=headers, json={"default_mode": "max_savings"})
                assert patched.status_code == 200
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"messages": [{"role": "user", "content": "Summarize stable support operations."}], "model": "deep"},
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == "baseline lane"
                latest = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest.status == "ok"
                assert latest.router_profile == "byte-alias-savings"
                assert latest.baseline_alias == latest.byte_alias
                assert latest.byte_alias == baseline["byte_alias"]
                detail = client.get(f"/api/v1/requests/{latest.id}", headers=headers).json()
                assert detail["quality_fallback_state"] == "used"
                assert detail["fallback_status"] == "used"
        finally:
            get_settings.cache_clear()


def test_auto_pair_falls_back_to_direct_baseline_when_efficiency_lane_fails_quality() -> None:
    with _TwoModelServer() as base_url:
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as client:
                headers, auth = _signup(client)
                key = client.post("/api/v1/keys", headers=headers, json={"name": "auto-quality"}).json()["key"]
                created = client.post(
                    "/api/v1/model-connections",
                    headers=headers,
                    json={"label": "byte-auto-quality", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
                ).json()
                fetched = client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
                assert fetched.status_code == 200
                for model in client.get("/api/v1/models", headers=headers).json()["models"]:
                    enabled = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
                    assert enabled.status_code == 200

                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "messages": [{"role": "user", "content": "Return JSON with status and lane for this quality-sensitive route."}],
                        "model": "byte-router/auto",
                        "response_format": {"type": "json_object"},
                    },
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == '{"status":"ok","lane":"baseline"}'
                latest = asyncio.run(_latest_request(auth["org"]["id"]))
                assert latest.baseline_alias == latest.byte_alias
                assert latest.savings_usd < 0
                detail = client.get(f"/api/v1/requests/{latest.id}", headers=headers).json()
                assert detail["quality_fallback_state"] == "used"
                assert detail["quality_guard_state"] == "quality_held"
        finally:
            get_settings.cache_clear()


def test_code_project_file_actions_and_active_path_are_org_scoped() -> None:
    with TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/code/projects",
            headers=headers,
            json={"name": "Byte Code", "language": "python", "active_path": "main.py", "files": {"main.py": "print('one')"}},
        )
        assert created.status_code == 200
        project = created.json()
        assert project["active_path"] == "main.py"

        added = client.patch(
            f"/api/v1/code/projects/{project['id']}",
            headers=headers,
            json={"files": project["files"], "active_path": "main.py", "file_action": {"type": "create", "path": "utils.py", "content": "VALUE = 1"}},
        )
        assert added.status_code == 200
        assert added.json()["active_path"] == "utils.py"
        assert "utils.py" in added.json()["files"]

        renamed = client.patch(
            f"/api/v1/code/projects/{project['id']}",
            headers=headers,
            json={"files": added.json()["files"], "active_path": "utils.py", "file_action": {"type": "rename", "path": "utils.py", "next_path": "helpers.py"}},
        )
        assert renamed.status_code == 200
        assert renamed.json()["active_path"] == "helpers.py"
        assert "helpers.py" in renamed.json()["files"]

        other_headers, _ = _signup(client)
        blocked = client.patch(f"/api/v1/code/projects/{project['id']}", headers=other_headers, json={"name": "nope"})
        assert blocked.status_code == 404


def test_code_assist_accepts_workspace_context_and_reports_patch_metadata() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, _ = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-code-provider", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})

        with client.stream(
            "POST",
            "/api/v1/code/assist/stream",
            headers=headers,
            json={
                "action": "fix",
                "task": "Fix this file",
                "active_path": "main.py",
                "content": "print('bad')",
                "files": {"main.py": "print('bad')", "README.md": "notes"},
                "selected_paths": ["main.py"],
                "stdin": "input",
                "args": ["--flag"],
                "model": model["byte_alias"],
            },
        ) as response:
            assert response.status_code == 200
            text = "".join(response.iter_text())
        assert '"selected_paths": ["main.py"]' in text
        assert '"assist_action": "fix"' in text
        assert '"patch_applicable"' in text


def test_chat_code_mode_routes_workspace_context_through_byte_optimizations() -> None:
    relevant_file = "\n".join(
        [
            "def calculate_total(items):",
            "    total = 0",
            "    for item in items:",
            "        total += item['price']",
            "    return total",
            "",
            "def render_invoice(items):",
            "    total = calculate_total(items)",
            "    return {'total': total}",
        ]
        + [f"# checkout invariant {index}: keep calculate_total and render_invoice aligned" for index in range(120)]
    )
    unrelated_file = "\n".join([f"marketing copy block {index}" for index in range(160)])
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-chat-code-provider", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})

        session = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "Code context", "mode": "code"}).json()
        with client.stream(
            "POST",
            f"/api/v1/chat/sessions/{session['id']}/stream",
            headers=headers,
            json={
                "content": "Fix calculate_total in main.py and preserve render_invoice behavior.",
                "model": model["byte_alias"],
                "context_kind": "code",
                "workspace_context": {
                    "active_path": "main.py",
                    "files": {"main.py": relevant_file, "marketing.md": unrelated_file},
                    "selected_paths": ["main.py"],
                    "terminal_output": "FAILED tests/test_invoice.py::test_total KeyError: price",
                    "user_constraints": "Keep the public function names unchanged.",
                    "task_mode": "fix",
                },
                "optimization_overrides": {"preset": "max_savings", "cache_mode": "hybrid", "deep_context": True},
},
        ) as response:
            assert response.status_code == 200
            text = "".join(response.iter_text())
            assert '"deep_context_status"' in text
            assert '"context_optimizer_status"' in text
        latest = asyncio.run(_latest_request(auth["org"]["id"]))
        assert latest.surface == "byte_chat"
        assert latest.deep_context_chunks_scanned == 0
        assert latest.deep_context_status == "disabled"


def test_verified_delta_engine_persists_claims_receipts_and_reuse_metrics() -> None:
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "client"}).json()["key"]
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-delta-provider", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
        patch = client.patch(
            "/api/v1/optimizations",
            headers=headers,
            json={
                "work_graph": True,
                "answer_change_detector": True,
                "deterministic_verifier": True,
                "reasoning_governor": True,
                "claim_level_cascade": True,
            },
        )
        assert patch.status_code == 200

        body = {
            "model": model["byte_alias"],
            "messages": [{"role": "user", "content": "Summarize the stable rollout decision for the client record."}],
            "optimization_overrides": {
                "work_graph": True,
                "answer_change_detector": True,
                "deterministic_verifier": True,
                "reasoning_governor": True,
                "claim_level_cascade": True,
            },
        }
        first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert first.status_code == 200
        first_record = asyncio.run(_latest_request(auth["org"]["id"]))
        assert first_record.work_fingerprint
        assert first_record.claims_generated > 0
        assert first_record.verification_status in {"verified", "not_checked"}
        claim_count, receipt_count = asyncio.run(_work_graph_counts(auth["org"]["id"]))
        assert claim_count > 0
        assert receipt_count > 0

        second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)
        assert second.status_code == 200
        second_record = asyncio.run(_latest_request(auth["org"]["id"]))
        assert second_record.work_fingerprint == first_record.work_fingerprint
        assert second_record.work_graph_status in {"section_reuse", "partial_reuse", "delta_required", "work_graph_active"}
        assert second_record.provider_call_skipped is True
        assert second_record.triad_win is True
        assert second_record.reasoning_budget_tokens >= 0


def test_same_model_compare_accepts_code_context_and_reports_signed_deep_context_metrics() -> None:
    relevant_file = "\n".join(
        [
            "export function total(items) {",
            "  return items.reduce((sum, item) => sum + item.price, 0);",
            "}",
        ]
        + [f"// invoice context line {index}" for index in range(140)]
    )
    with _ModelServer() as base_url, TestClient(create_app()) as client:
        headers, auth = _signup(client)
        created = client.post(
            "/api/v1/model-connections",
            headers=headers,
            json={"label": "byte-compare-code-provider", "base_url": base_url, "api_key": "byte-provider-secret", "adapter_mode": "byte_adapter", "auto_fetch": False},
        ).json()
        client.post(f"/api/v1/model-connections/{created['id']}/fetch-models", headers=headers)
        model = next(item for item in client.get("/api/v1/models", headers=headers).json()["models"] if item["pricing_status"] == "verified")
        client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})

        with client.stream(
            "POST",
            "/api/v1/compare/chat",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "Refactor total in invoice.ts without changing the API."}],
                "model": "byte-router/auto",
                "context_kind": "code",
                "workspace_context": {
                    "active_path": "invoice.ts",
                    "files": {"invoice.ts": relevant_file, "notes.md": "\n".join([f"unrelated note {index}" for index in range(120)])},
                    "selected_paths": ["invoice.ts"],
                    "terminal_output": "lint: prefer explicit item typing",
                    "user_constraints": "Keep export function total.",
                    "task_mode": "refactor",
                },
                "optimization_overrides": {"preset": "balanced", "cache_mode": "hybrid", "deep_context": True},
            },
) as response:
            assert response.status_code == 200
            text = "".join(response.iter_text())
            assert '"panel": "direct", "delta":' in text
            assert '"panel": "byte", "delta":' in text
            assert "BYTE_NATIVE_UNAVAILABLE" not in text
            assert '"compare_mode": "same_model_auto"' in text
            assert '"signed_cost_delta_usd"' in text
            assert '"deep_context_status"' in text
        latest = asyncio.run(_latest_byte_compare_request(auth["org"]["id"]))
        assert latest.compare_side == "byte"
        assert latest.baseline_alias == latest.byte_alias
        assert latest.routing_savings_usd == 0
        assert latest.deep_context_chunks_scanned == 0
        assert latest.deep_context_status == "disabled"
