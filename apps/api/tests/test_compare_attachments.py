"""C1c: per-lane compare transcripts, pair readiness gate, per-lane attachment proof,
and the chat-session attachment carry (migration 0104).

Old behaviour these tests pin against:
 * ``_chat_request_for_compare(byte_side=...)`` ignored byte_side -- BOTH lanes were
   built from the same ``messages`` list, so the web UI's shared history (the byte
   lane's answers) poisoned the direct lane and vice versa;
 * the lanes resolved attachments independently at different times with no readiness
   gate (the incident's race);
 * compare_summary had no per-lane attachment proof;
 * a chat turn's attachments were bound to the CURRENT send only -- the follow-up
   "Tell me about this in pointers." rebuilt its request without the document.

Hermetic: fresh uuid orgs; in-process provider servers / monkeypatched natives.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.models import ByteChatMessage
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient

DIRECT_MARKER = "DIRECTLANEMARKER_ALPHA_77"
BYTE_MARKER = "BYTELANEMARKER_BETA_42"
QUESTION = "Tell me about this in pointers."


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"owner-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Org {suffix}"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return {"Authorization": f"Bearer {payload['access_token']}"}, payload


def _sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        data = block.removeprefix("data: ").strip()
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


class _CaptureHandler(BaseHTTPRequestHandler):
    """One priced model; records every completion request body it serves."""

    captured: list[dict[str, Any]] = []

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            "data": [
                {"id": "byte-capture-alpha", "label": "Byte Capture Alpha", "context_window": 8192, "pricing": {"input_per_1m": 1.0, "output_per_1m": 3.0, "currency": "USD"}},
            ]
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError:
            payload = {}
        type(self).captured.append(payload)
        usage = {"prompt_tokens": 12, "completion_tokens": 6}
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in (
                {"choices": [{"delta": {"content": "Byte compare "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "answer"}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
            ):
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({
            "id": "byte-capture",
            "object": "chat.completion",
            "model": str(payload.get("model") or "byte-capture-alpha"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Byte compare answer"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 18, **usage},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


class _CaptureServer:
    def __enter__(self) -> str:
        _CaptureHandler.captured = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.thread.join(timeout=2)


def _enable_capture_model(client: TestClient, headers: dict[str, str], base_url: str) -> str:
    created = client.post(
        "/api/v1/model-connections",
        headers=headers,
        json={"label": "capture", "base_url": base_url, "api_key": f"{'sk'}-capture-{uuid4().hex}", "gateway_mode": "byte_compatible", "auto_fetch": False},
    )
    assert created.status_code == 200, created.text
    fetched = client.post(f"/api/v1/model-connections/{created.json()['id']}/fetch-models", headers=headers)
    assert fetched.status_code == 200, fetched.text
    models = client.get("/api/v1/models", headers=headers).json()["models"]
    model = next(item for item in models if item["pricing_status"] == "verified")
    patched = client.patch(f"/api/v1/models/{model['id']}", headers=headers, json={"enabled": True, "compare_enabled": True})
    assert patched.status_code == 200, patched.text
    return model["byte_alias"]


def _upload(client: TestClient, headers: dict[str, str], filename: str, body: bytes, mime: str) -> dict[str, Any]:
    response = client.post("/api/v1/attachments", headers=headers, files={"file": (filename, body, mime)})
    assert response.status_code == 200, response.text
    return response.json()


# --------------------------------------------------------------------------- #
# Per-lane transcripts
# --------------------------------------------------------------------------- #
def test_compare_lanes_use_their_own_histories() -> None:
    """Each lane's provider call carries ITS OWN transcript. Old code: byte_side was
    dead and both lanes were built from the shared ``messages`` -- neither capture
    would contain a lane marker."""
    get_settings.cache_clear()
    try:
        with _CaptureServer() as base_url, TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = _enable_capture_model(client, headers, base_url)
            with client.stream(
                "POST",
                "/api/v1/compare/chat",
                headers=headers,
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": QUESTION}],
                    "direct_messages": [
                        {"role": "user", "content": f"Earlier direct question about {DIRECT_MARKER}."},
                        {"role": "assistant", "content": f"Direct lane answer mentioning {DIRECT_MARKER}."},
                        {"role": "user", "content": QUESTION},
                    ],
                    "byte_messages": [
                        {"role": "user", "content": f"Earlier byte question about {BYTE_MARKER}."},
                        {"role": "assistant", "content": f"Byte lane answer mentioning {BYTE_MARKER}."},
                        {"role": "user", "content": QUESTION},
                    ],
                },
            ) as response:
                assert response.status_code == 200
                text = "".join(response.iter_text())
            events = _sse_events(text)
            assert sum(1 for event in events if event.get("done") and event.get("panel")) >= 2

            blobs = [
                "\n".join(str(item.get("content") or "") for item in (capture.get("messages") or []))
                for capture in _CaptureHandler.captured
            ]
            direct_calls = [blob for blob in blobs if DIRECT_MARKER in blob]
            byte_calls = [blob for blob in blobs if BYTE_MARKER in blob]
            assert direct_calls, f"no provider call saw the direct lane history: {blobs}"
            assert byte_calls, f"no provider call saw the byte lane history: {blobs}"
            # No call ever mixes the two lanes' transcripts.
            assert all(BYTE_MARKER not in blob for blob in direct_calls)
            assert all(DIRECT_MARKER not in blob for blob in byte_calls)
    finally:
        get_settings.cache_clear()


def test_compare_without_lane_histories_is_back_compatible() -> None:
    get_settings.cache_clear()
    try:
        with _CaptureServer() as base_url, TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = _enable_capture_model(client, headers, base_url)
            with client.stream(
                "POST",
                "/api/v1/compare/chat",
                headers=headers,
                json={"model": alias, "messages": [{"role": "user", "content": f"Shared history {DIRECT_MARKER}"}]},
            ) as response:
                assert response.status_code == 200
                text = "".join(response.iter_text())
            assert sum(1 for event in _sse_events(text) if event.get("done")) >= 2
            blobs = [
                "\n".join(str(item.get("content") or "") for item in (capture.get("messages") or []))
                for capture in _CaptureHandler.captured
            ]
            assert sum(1 for blob in blobs if DIRECT_MARKER in blob) >= 2  # both lanes saw the shared history
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Pair readiness gate
# --------------------------------------------------------------------------- #
def test_compare_pair_not_ready_fails_both_panels_loudly() -> None:
    get_settings.cache_clear()
    try:
        with _CaptureServer() as base_url, TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = _enable_capture_model(client, headers, base_url)
            failed = _upload(client, headers, "broken.pdf", b"not a pdf at all", "application/pdf")
            assert failed["status"] == "failed"
            with client.stream(
                "POST",
                "/api/v1/compare/chat",
                headers=headers,
                json={"model": alias, "messages": [{"role": "user", "content": QUESTION}], "attachment_ids": [failed["id"]]},
            ) as response:
                assert response.status_code == 200
                text = "".join(response.iter_text())
            events = _sse_events(text)
            error_panels = {event["panel"] for event in events if event.get("error") == "BYTE_ATTACHMENT_NOT_READY"}
            assert error_panels == {"direct", "byte"}
            done_events = [event for event in events if event.get("done") and event.get("panel")]
            assert {event["panel"] for event in done_events} == {"direct", "byte"}
            assert all(event["metrics"]["status"] == "error" for event in done_events)
            assert all(event["metrics"]["error_code"] == "BYTE_ATTACHMENT_NOT_READY" for event in done_events)
            # The gate fired BEFORE either lane launched: no provider completion call.
            assert _CaptureHandler.captured == []
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Per-lane attachments_used in compare_summary
# --------------------------------------------------------------------------- #
def test_compare_summary_lists_both_lanes_attachments_used() -> None:
    get_settings.cache_clear()
    try:
        with _CaptureServer() as base_url, TestClient(create_app()) as client:
            headers, _ = _signup(client)
            alias = _enable_capture_model(client, headers, base_url)
            doc = _upload(
                client, headers, "term-sheet.md",
                ("## Valuation\n\n" + "The investment is $2.5M at a fixed pre-money valuation. " * 12).encode(),
                "text/markdown",
            )
            assert doc["status"] == "ready"
            with client.stream(
                "POST",
                "/api/v1/compare/chat",
                headers=headers,
                json={"model": alias, "messages": [{"role": "user", "content": QUESTION}], "attachment_ids": [doc["id"]]},
            ) as response:
                assert response.status_code == 200
                text = "".join(response.iter_text())
            events = _sse_events(text)
            byte_done = next(event for event in events if event.get("done") and event.get("panel") == "byte")
            summary = byte_done["metrics"]["compare_summary"]
            for key in ("direct_attachments_used", "byte_attachments_used"):
                used = summary[key]
                assert len(used) == 1, f"{key}: {used}"
                assert used[0]["id"] == doc["id"]
                assert len(used[0]["sha256"]) == 64
                assert used[0]["delivered_tokens"] > 0
            # Both lanes proved the SAME document (the pair gate resolved it once).
            assert summary["direct_attachments_used"][0]["sha256"] == summary["byte_attachments_used"][0]["sha256"]
            # The transient executed transcripts never ride the SSE payload.
            assert "_executed_messages" not in text
            # Both provider calls actually carried the document's content.
            blobs = [
                "\n".join(str(item.get("content") or "") for item in (capture.get("messages") or []))
                for capture in _CaptureHandler.captured
            ]
            assert sum(1 for blob in blobs if "$2.5M" in blob) >= 2
    finally:
        get_settings.cache_clear()


# --------------------------------------------------------------------------- #
# Chat-session attachment carry (migration 0104)
# --------------------------------------------------------------------------- #
def test_chat_session_attachment_carries_into_next_turn(monkeypatch) -> None:
    """Turn 1 sends the document; turn 2 asks the anaphoric follow-up WITHOUT
    re-attaching. Old code rebuilt turn 2's request with no attachment_ids, so the
    provider call had no document text (the incident's carry gap)."""
    captured: list[dict[str, Any]] = []

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append(payload)
        return ByteNativeResult(content="Byte answer", usage={"prompt_tokens": 9, "completion_tokens": 4}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", fake_complete)
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            endpoint = client.post(
                "/api/v1/endpoints",
                headers=headers,
                json={"label": "carry-endpoint", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
            )
            assert endpoint.status_code == 200, endpoint.text
            alias_name = f"byte-carry-{uuid4().hex[:8]}"
            alias = client.post(
                "/api/v1/aliases",
                headers=headers,
                json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 0.2, "output_price_per_million": 0.6},
            )
            assert alias.status_code == 200, alias.text
            doc = _upload(
                client, headers, "term-sheet.md",
                ("## Valuation\n\n" + "The investment is $2.5M at a fixed pre-money valuation. " * 12).encode(),
                "text/markdown",
            )
            assert doc["status"] == "ready"
            created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "carry", "mode": "chat"}).json()

            turn_one = client.post(
                f"/api/v1/chat/sessions/{created['id']}/send",
                headers=headers,
                json={"content": "Explain the term sheet.", "model": alias_name, "attachment_ids": [doc["id"]]},
            )
            assert turn_one.status_code == 200, turn_one.text
            assert captured, "turn 1 made no provider call"
            blob_one = "\n".join(str(item.get("content") or "") for item in (captured[-1].get("messages") or []))
            assert "$2.5M" in blob_one

            captured.clear()
            turn_two = client.post(
                f"/api/v1/chat/sessions/{created['id']}/send",
                headers=headers,
                json={"content": QUESTION, "model": alias_name},
            )
            assert turn_two.status_code == 200, turn_two.text
            assert captured, "turn 2 made no provider call"
            blob_two = "\n".join(str(item.get("content") or "") for item in (captured[-1].get("messages") or []))
            # The carried document's content rides turn 2's provider call.
            assert "$2.5M" in blob_two

            # The turn-1 user row persisted its attachment set (migration 0104).
            async def _persisted() -> list[str]:
                async with SessionLocal() as session:
                    from sqlalchemy import select

                    rows = (
                        await session.execute(
                            select(ByteChatMessage)
                            .where(ByteChatMessage.session_id == created["id"], ByteChatMessage.role == "user")
                            .order_by(ByteChatMessage.created_at)
                        )
                    ).scalars().all()
                    return [row.attachment_ids_json for row in rows]

            persisted = asyncio.run(_persisted())
            assert json.loads(persisted[0]) == [doc["id"]]
            assert json.loads(persisted[1]) == []
    finally:
        get_settings.cache_clear()


def test_deleted_historical_attachment_never_bricks_the_session(monkeypatch) -> None:
    async def fake_complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="Byte answer", usage={"prompt_tokens": 9, "completion_tokens": 4}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", fake_complete)
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _ = _signup(client)
            endpoint = client.post(
                "/api/v1/endpoints",
                headers=headers,
                json={"label": "carry-endpoint-2", "endpoint_url": "https://provider.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
            ).json()
            alias_name = f"byte-carry2-{uuid4().hex[:8]}"
            client.post(
                "/api/v1/aliases",
                headers=headers,
                json={"endpoint_id": endpoint["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 0.2, "output_price_per_million": 0.6},
            )
            doc = _upload(client, headers, "notes.md", b"## Plan\n\nLaunch on 2026-09-01 with a fixed budget.", "text/markdown")
            created = client.post("/api/v1/chat/sessions", headers=headers, json={"title": "carry2", "mode": "chat"}).json()
            first = client.post(
                f"/api/v1/chat/sessions/{created['id']}/send",
                headers=headers,
                json={"content": "Explain the plan.", "model": alias_name, "attachment_ids": [doc["id"]]},
            )
            assert first.status_code == 200, first.text
            # The document is deleted between turns; the historical carry must drop it
            # instead of failing every later turn with a 409.
            assert client.delete(f"/api/v1/attachments/{doc['id']}", headers=headers).status_code == 200
            second = client.post(
                f"/api/v1/chat/sessions/{created['id']}/send",
                headers=headers,
                json={"content": QUESTION, "model": alias_name},
            )
            assert second.status_code == 200, second.text
    finally:
        get_settings.cache_clear()


