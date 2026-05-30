from __future__ import annotations

import asyncio
import json
from typing import Any

from byte_api import byte_batch as bb
from byte_api.native_adapters import BYTE_MESSAGES


# ---------------------------------------------------------------------------
# Fake httpx response / client so no real network calls happen.
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.text = text

    def json(self) -> Any:
        return self._json


class FakeAsyncClient:
    """Drop-in replacement for httpx.AsyncClient used as an async context manager.

    Responses are popped in order from per-method queues so the sequence of
    upload -> batch-create -> poll calls can be scripted deterministically.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Class-level queues are set by each test before constructing.
        self.post_calls: list[dict[str, Any]] = []
        self.get_calls: list[dict[str, Any]] = []

    async def __aenter__(self) -> FakeAsyncClient:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def post(self, url: str, **kwargs: Any) -> FakeResponse:
        FakeAsyncClient.last.post_calls.append({"url": url, **kwargs})
        return FakeAsyncClient.post_responses.pop(0)

    async def get(self, url: str, **kwargs: Any) -> FakeResponse:
        FakeAsyncClient.last.get_calls.append({"url": url, **kwargs})
        return FakeAsyncClient.get_responses.pop(0)


# Shared script slots (reset by _install).
FakeAsyncClient.post_responses = []
FakeAsyncClient.get_responses = []
FakeAsyncClient.last = None


def _install(monkeypatch_targets: Any, post: list[FakeResponse], get: list[FakeResponse]) -> FakeAsyncClient:
    FakeAsyncClient.post_responses = list(post)
    FakeAsyncClient.get_responses = list(get)

    created: dict[str, FakeAsyncClient] = {}

    def factory(*args: Any, **kwargs: Any) -> FakeAsyncClient:
        client = FakeAsyncClient(*args, **kwargs)
        FakeAsyncClient.last = client
        created["client"] = client
        return client

    bb.httpx.AsyncClient = factory  # type: ignore[assignment]
    return created  # type: ignore[return-value]


_REAL_ASYNC_CLIENT = bb.httpx.AsyncClient


def _restore() -> None:
    bb.httpx.AsyncClient = _REAL_ASYNC_CLIENT  # type: ignore[assignment]


def _req(custom_id: str | None = None, model_ref: str = "gpt-test") -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": "hello"}],
        "model_ref": model_ref,
    }
    if custom_id is not None:
        body["custom_id"] = custom_id
    return body


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
def test_batch_submission_as_dict() -> None:
    sub = bb.BatchSubmission("bid", "openai", 3, ["a", "b"], "submitted", "")
    d = sub.as_dict()
    assert d == {
        "provider_batch_id": "bid",
        "provider": "openai",
        "request_count": 3,
        "status": "submitted",
        "error": "",
    }
    # custom_ids intentionally excluded from as_dict
    assert "custom_ids" not in d
    assert sub.custom_ids == ["a", "b"]


def test_batch_submission_defaults() -> None:
    sub = bb.BatchSubmission("x", "anthropic", 0)
    assert sub.custom_ids == []
    assert sub.status == "submitted"
    assert sub.error == ""


def test_batch_result_as_dict() -> None:
    res = bb.BatchResult("cid", "text", {"prompt_tokens": 1}, "stop", "")
    d = res.as_dict()
    assert d == {
        "custom_id": "cid",
        "content": "text",
        "usage": {"prompt_tokens": 1},
        "finish_reason": "stop",
        "error": "",
    }


def test_batch_result_defaults() -> None:
    res = bb.BatchResult("cid")
    assert res.content == ""
    assert res.usage == {}
    assert res.finish_reason == ""
    assert res.error == ""


# ---------------------------------------------------------------------------
# Header builders
# ---------------------------------------------------------------------------
def test_openai_headers() -> None:
    h = bb._openai_headers("sk-secret")
    assert h["Authorization"] == "Bearer sk-secret"
    assert h["Content-Type"] == "application/json"


def test_anthropic_headers() -> None:
    h = bb._anthropic_headers("sk-ant")
    assert h["x-api-key"] == "sk-ant"
    assert h["anthropic-version"] == "2023-06-01"
    assert h["content-type"] == "application/json"


# ---------------------------------------------------------------------------
# JSONL / request builders
# ---------------------------------------------------------------------------
def test_build_openai_jsonl_with_custom_id() -> None:
    out = bb._build_openai_jsonl([_req("c1", "gpt-4o")])
    rows = [json.loads(line) for line in out.splitlines()]
    assert len(rows) == 1
    assert rows[0]["custom_id"] == "c1"
    assert rows[0]["method"] == "POST"
    assert rows[0]["url"] == "/v1/chat/completions"
    assert rows[0]["body"]["model"] == "gpt-4o"


def test_build_openai_jsonl_generates_custom_id() -> None:
    out = bb._build_openai_jsonl([_req(None, "gpt-4o")])
    rows = [json.loads(line) for line in out.splitlines()]
    assert len(rows) == 1
    # auto-generated 16-char hex id
    assert len(rows[0]["custom_id"]) == 16
    assert rows[0]["custom_id"].strip() != ""


def test_build_openai_jsonl_multiple() -> None:
    out = bb._build_openai_jsonl([_req("a"), _req("b")])
    assert len(out.splitlines()) == 2


def test_build_anthropic_requests_with_custom_id() -> None:
    out = bb._build_anthropic_requests([_req("c1", "claude-x")])
    assert len(out) == 1
    assert out[0]["custom_id"] == "c1"
    assert out[0]["params"]["model"] == "claude-x"


def test_build_anthropic_requests_generates_custom_id() -> None:
    out = bb._build_anthropic_requests([_req(None, "claude-x")])
    assert len(out[0]["custom_id"]) == 16


# ---------------------------------------------------------------------------
# detect_batch_provider
# ---------------------------------------------------------------------------
def test_detect_batch_provider_anthropic() -> None:
    assert bb.detect_batch_provider(BYTE_MESSAGES) == "anthropic"
    # legacy alias resolves to BYTE_MESSAGES too
    assert bb.detect_batch_provider("byte_native_messages") == "anthropic"


def test_detect_batch_provider_openai() -> None:
    assert bb.detect_batch_provider("byte_compatible") == "openai"
    assert bb.detect_batch_provider("") == "openai"
    assert bb.detect_batch_provider("byte_reasoning") == "openai"


# ---------------------------------------------------------------------------
# submit_openai_batch
# ---------------------------------------------------------------------------
def test_submit_openai_batch_success() -> None:
    _install(
        None,
        post=[
            FakeResponse(200, {"id": "file-123"}),
            FakeResponse(200, {"id": "batch-abc"}),
        ],
        get=[],
    )
    try:
        sub = asyncio.run(
            bb.submit_openai_batch("https://api.test/v1/", "sk", [_req("c1"), _req("c2")])
        )
    finally:
        _restore()
    assert sub.provider_batch_id == "batch-abc"
    assert sub.provider == "openai"
    assert sub.request_count == 2
    assert sub.status == "submitted"
    assert sub.custom_ids == ["c1", "c2"]
    # trailing slash trimmed -> /files endpoint
    assert FakeAsyncClient.last.post_calls[0]["url"] == "https://api.test/v1/files"
    assert FakeAsyncClient.last.post_calls[1]["url"] == "https://api.test/v1/batches"


def test_submit_openai_batch_upload_failure() -> None:
    _install(None, post=[FakeResponse(500, {})], get=[])
    try:
        sub = asyncio.run(bb.submit_openai_batch("https://api.test/v1", "sk", [_req("c1")]))
    finally:
        _restore()
    assert sub.provider_batch_id == ""
    assert sub.status == "failed"
    assert "file upload 500" in sub.error
    assert sub.custom_ids == ["c1"]


def test_submit_openai_batch_create_failure() -> None:
    _install(
        None,
        post=[FakeResponse(200, {"id": "file-1"}), FakeResponse(400, {})],
        get=[],
    )
    try:
        sub = asyncio.run(bb.submit_openai_batch("https://api.test/v1", "sk", [_req("c1")]))
    finally:
        _restore()
    assert sub.status == "failed"
    assert "batch create 400" in sub.error


def test_submit_openai_batch_custom_window() -> None:
    _install(
        None,
        post=[FakeResponse(200, {"id": "f"}), FakeResponse(200, {"id": "b"})],
        get=[],
    )
    try:
        asyncio.run(
            bb.submit_openai_batch(
                "https://api.test/v1", "sk", [_req("c1")], completion_window="48h"
            )
        )
    finally:
        _restore()
    assert FakeAsyncClient.last.post_calls[1]["json"]["completion_window"] == "48h"


# ---------------------------------------------------------------------------
# submit_anthropic_batch
# ---------------------------------------------------------------------------
def test_submit_anthropic_batch_success() -> None:
    _install(None, post=[FakeResponse(200, {"id": "msgbatch-1"})], get=[])
    try:
        sub = asyncio.run(
            bb.submit_anthropic_batch("https://api.anthropic/v1/", "sk-ant", [_req("c1")])
        )
    finally:
        _restore()
    assert sub.provider_batch_id == "msgbatch-1"
    assert sub.provider == "anthropic"
    assert sub.status == "submitted"
    assert FakeAsyncClient.last.post_calls[0]["url"] == "https://api.anthropic/v1/messages/batches"


def test_submit_anthropic_batch_failure() -> None:
    _install(None, post=[FakeResponse(403, {})], get=[])
    try:
        sub = asyncio.run(
            bb.submit_anthropic_batch("https://api.anthropic/v1", "sk-ant", [_req("c1")])
        )
    finally:
        _restore()
    assert sub.status == "failed"
    assert "batch create 403" in sub.error


# ---------------------------------------------------------------------------
# poll_openai_batch
# ---------------------------------------------------------------------------
def test_poll_openai_batch_request_error() -> None:
    _install(None, post=[], get=[FakeResponse(500, {})])
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "error"
    assert results == []


def test_poll_openai_batch_in_progress() -> None:
    _install(None, post=[], get=[FakeResponse(200, {"status": "in_progress"})])
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "in_progress"
    assert results == []


def test_poll_openai_batch_default_status() -> None:
    # status missing -> defaults to in_progress (not terminal)
    _install(None, post=[], get=[FakeResponse(200, {})])
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "in_progress"
    assert results == []


def test_poll_openai_batch_completed_no_output_file() -> None:
    _install(None, post=[], get=[FakeResponse(200, {"status": "completed"})])
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "completed"
    assert results == []


def test_poll_openai_batch_completed_file_fetch_error() -> None:
    _install(
        None,
        post=[],
        get=[
            FakeResponse(200, {"status": "completed", "output_file_id": "of-1"}),
            FakeResponse(404, {}),
        ],
    )
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "completed"
    assert results == []


def test_poll_openai_batch_completed_with_results() -> None:
    line_ok = json.dumps(
        {
            "custom_id": "c1",
            "response": {
                "body": {
                    "choices": [
                        {"message": {"content": "answer"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }
            },
        }
    )
    line_err = json.dumps({"custom_id": "c2", "error": {"message": "boom"}})
    line_empty_choices = json.dumps({"custom_id": "c3", "response": {"body": {"choices": []}}})
    file_text = "\n".join(["not-json{", line_ok, line_err, line_empty_choices]) + "\n"
    _install(
        None,
        post=[],
        get=[
            FakeResponse(200, {"status": "completed", "output_file_id": "of-1"}),
            FakeResponse(200, {}, text=file_text),
        ],
    )
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "completed"
    # bad json line skipped -> 3 parsed rows
    by_id = {r.custom_id: r for r in results}
    assert set(by_id) == {"c1", "c2", "c3"}
    assert by_id["c1"].content == "answer"
    assert by_id["c1"].finish_reason == "stop"
    assert by_id["c1"].usage == {"prompt_tokens": 5, "completion_tokens": 2}
    assert by_id["c1"].error == ""
    assert by_id["c2"].error == "boom"
    assert by_id["c2"].content == ""
    assert by_id["c3"].content == ""
    assert by_id["c3"].finish_reason == ""


def test_poll_openai_batch_failed_terminal_no_output() -> None:
    _install(None, post=[], get=[FakeResponse(200, {"status": "failed"})])
    try:
        status, results = asyncio.run(bb.poll_openai_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "failed"
    assert results == []


# ---------------------------------------------------------------------------
# poll_anthropic_batch
# ---------------------------------------------------------------------------
def test_poll_anthropic_batch_request_error() -> None:
    _install(None, post=[], get=[FakeResponse(500, {})])
    try:
        status, results = asyncio.run(bb.poll_anthropic_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "error"
    assert results == []


def test_poll_anthropic_batch_in_progress() -> None:
    _install(None, post=[], get=[FakeResponse(200, {"processing_status": "in_progress"})])
    try:
        status, results = asyncio.run(bb.poll_anthropic_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "in_progress"
    assert results == []


def test_poll_anthropic_batch_default_status() -> None:
    _install(None, post=[], get=[FakeResponse(200, {})])
    try:
        status, results = asyncio.run(bb.poll_anthropic_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "in_progress"
    assert results == []


def test_poll_anthropic_batch_ended_results_error() -> None:
    _install(
        None,
        post=[],
        get=[FakeResponse(200, {"processing_status": "ended"}), FakeResponse(429, {})],
    )
    try:
        status, results = asyncio.run(bb.poll_anthropic_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "ended"
    assert results == []


def test_poll_anthropic_batch_ended_with_results() -> None:
    line_ok = json.dumps(
        {
            "custom_id": "c1",
            "result": {
                "message": {
                    "content": [
                        {"type": "text", "text": "hel"},
                        {"type": "text", "text": "lo"},
                        "not-a-dict",
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                }
            },
        }
    )
    line_err = json.dumps({"custom_id": "c2", "result": {"error": {"message": "denied"}}})
    line_empty = json.dumps({"custom_id": "c3", "result": {"message": {}}})
    results_text = "\n".join(["@@bad", line_ok, line_err, line_empty]) + "\n"
    _install(
        None,
        post=[],
        get=[
            FakeResponse(200, {"processing_status": "ended"}),
            FakeResponse(200, {}, text=results_text),
        ],
    )
    try:
        status, results = asyncio.run(bb.poll_anthropic_batch("https://api/v1", "sk", "b1"))
    finally:
        _restore()
    assert status == "ended"
    by_id = {r.custom_id: r for r in results}
    assert set(by_id) == {"c1", "c2", "c3"}
    # text blocks concatenated, non-dict block skipped
    assert by_id["c1"].content == "hello"
    assert by_id["c1"].finish_reason == "end_turn"
    assert by_id["c1"].usage == {"input_tokens": 3, "output_tokens": 1}
    assert by_id["c1"].error == ""
    assert by_id["c2"].error == "denied"
    assert by_id["c2"].content == ""
    assert by_id["c3"].content == ""
    assert by_id["c3"].finish_reason == ""


# ---------------------------------------------------------------------------
# submit_provider_batch dispatch
# ---------------------------------------------------------------------------
def test_submit_provider_batch_anthropic() -> None:
    _install(None, post=[FakeResponse(200, {"id": "msgbatch-z"})], get=[])
    try:
        sub = asyncio.run(
            bb.submit_provider_batch("https://api/v1", "sk", BYTE_MESSAGES, [_req("c1")])
        )
    finally:
        _restore()
    assert sub.provider == "anthropic"
    assert sub.provider_batch_id == "msgbatch-z"


def test_submit_provider_batch_openai() -> None:
    _install(
        None,
        post=[FakeResponse(200, {"id": "f"}), FakeResponse(200, {"id": "b-openai"})],
        get=[],
    )
    try:
        sub = asyncio.run(
            bb.submit_provider_batch(
                "https://api/v1", "sk", "byte_compatible", [_req("c1")], completion_window="24h"
            )
        )
    finally:
        _restore()
    assert sub.provider == "openai"
    assert sub.provider_batch_id == "b-openai"


# ---------------------------------------------------------------------------
# poll_provider_batch dispatch
# ---------------------------------------------------------------------------
def test_poll_provider_batch_anthropic() -> None:
    _install(None, post=[], get=[FakeResponse(200, {"processing_status": "in_progress"})])
    try:
        status, results = asyncio.run(
            bb.poll_provider_batch("https://api/v1", "sk", BYTE_MESSAGES, "b1")
        )
    finally:
        _restore()
    assert status == "in_progress"
    assert results == []


def test_poll_provider_batch_openai() -> None:
    _install(None, post=[], get=[FakeResponse(200, {"status": "in_progress"})])
    try:
        status, results = asyncio.run(
            bb.poll_provider_batch("https://api/v1", "sk", "byte_compatible", "b1")
        )
    finally:
        _restore()
    assert status == "in_progress"
    assert results == []
