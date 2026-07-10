"""BYTE-4: a streamed tool-call's arguments JSON must never be truncated before its final field.

The failure mode (opencode's edit -> "Missing key [newString]"): on a MIXED turn the model streams
leading assistant TEXT and THEN a tool_calls block whose arguments contain literal braces (e.g. code in
a newString field). The live stream shaper, seeing the leading text close a JSON-looking structure (or
trip a filler / code-fence / repetition rule), tore the upstream down BEFORE the tool-call block was
emitted, so the tool arguments arrived clipped.

Three layers + a never-worse control:
  L1 (unit, reassembly): the native translators reassemble a tool call whose LAST argument fragment
     carries literal braces -> every key present and the arguments parse. Covers the Anthropic stateful
     reassembler and the OpenAI compatible-delta shape.
  L2 (unit, no server-side stop): a tools request derives NO structural stop terminator (so a future
     stop candidate can never halt a streamed tool-call mid-arguments); a json_format request still
     does (positive control).
  L3 (e2e): a mixed text+tool turn on the maximum preset with the live shaper fully on keeps the
     upstream open through the tool-call block; the reassembled arguments parse with every key, the
     terminal finish_reason is tool_calls, and no truncation flag is set.
  Never-worse control: a json_object (no tools) turn still terminates on a clean stop over valid JSON.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.native_adapters import (
    ByteNativeDelta,
    _compatible_delta,
    _MessagesStreamState,
)
from byte_api.schemas import ChatRequest
from byte_stream_interceptor.engine import create_interceptor, interceptor_stop_sequences
from fastapi.testclient import TestClient

# A tool-call arguments blob with literal braces / brackets INSIDE a string value. The closing brace of
# the function body and the closing brace of the JSON object both arrive in the final fragment, so any
# brace-counting shaper that ignores string spans would mis-close it early.
_ARGS_OBJECT = {
    "path": "src/widget.ts",
    "oldString": "return null;",
    "newString": "function build(opts) { return { ok: true, items: [1, 2, 3] }; }",
}
_ARGS_JSON = json.dumps(_ARGS_OBJECT)


def _create_alias(client: TestClient, alias_name: str) -> None:
    """Register a byte_compatible endpoint + alias (provider call is monkeypatched in the e2e cases)."""
    endpoint = client.post(
        "/api/v1/endpoints",
        json={
            "label": f"endpoint-{alias_name}",
            "endpoint_url": "https://primary.provider.test/v1",
            "secret_key": f"secret-{alias_name}",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": f"primary-model-{uuid4().hex[:8]}",
            "input_price_per_million": 0.1,
            "output_price_per_million": 0.2,
        },
    )
    assert alias.status_code == 200


def _tools() -> list[dict[str, Any]]:
    """Two distinct tools so the request genuinely lets the model decide which to call (agentic)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Apply a string replacement to a file on disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "file path"},
                        "oldString": {"type": "string", "description": "text to replace"},
                        "newString": {"type": "string", "description": "replacement text"},
                    },
                    "required": ["path", "oldString", "newString"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "file path"}},
                    "required": ["path"],
                },
            },
        },
    ]


# ---------------------------------------------------------------------------
# Layer 1: native reassembly with literal braces in the LAST argument fragment
# ---------------------------------------------------------------------------


def test_anthropic_reassembles_tool_args_with_braces_in_last_fragment() -> None:
    # Split the arguments JSON so the closing function-body brace + the closing object brace land in the
    # final fragment. The stateful reassembler concatenates partial_json verbatim, so every key survives.
    split = _ARGS_JSON.rfind("[1, 2, 3] }; }")
    assert split > 0
    head, tail = _ARGS_JSON[:split], _ARGS_JSON[split:]
    # The opening braces are in the head; every CLOSING brace (the function body, the inner object, and
    # the JSON object itself) lands in the final fragment -- the exact shape a naive shaper mis-closes.
    assert "{" in head and "}" not in head
    assert tail.count("}") >= 3

    state = _MessagesStreamState()
    assert state.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_a", "name": "edit"}}).tool_calls == []
    assert state.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": head}}).tool_calls == []
    assert state.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": tail}}).tool_calls == []
    calls = list(state.feed({"type": "content_block_stop", "index": 0}).tool_calls)

    assert len(calls) == 1
    parsed = json.loads(calls[0]["function"]["arguments"])
    assert set(parsed) == {"path", "oldString", "newString"}
    assert parsed["newString"] == _ARGS_OBJECT["newString"]


def test_anthropic_reassembles_mixed_text_then_tool_call() -> None:
    # Leading text block, then a tool_use block: text flows AND the tool args reassemble with all keys.
    state = _MessagesStreamState()
    state.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    text_event = state.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Editing the file now. "}})
    assert text_event.delta == "Editing the file now. "
    state.feed({"type": "content_block_stop", "index": 0})
    state.feed({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_b", "name": "edit"}})
    state.feed({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": _ARGS_JSON}})
    calls = list(state.feed({"type": "content_block_stop", "index": 1}).tool_calls)
    assert len(calls) == 1
    parsed = json.loads(calls[0]["function"]["arguments"])
    assert set(parsed) == {"path", "oldString", "newString"}


def test_openai_compatible_delta_surfaces_tool_args_with_braces() -> None:
    # The OpenAI compatible-delta is stateless: a chunk carrying the complete arguments string (with
    # literal braces) surfaces it verbatim, keys intact.
    chunk = {
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "id": "call_x", "type": "function", "function": {"name": "edit", "arguments": _ARGS_JSON}}]},
                "finish_reason": None,
            }
        ]
    }
    event = _compatible_delta(chunk)
    assert len(event.tool_calls) == 1
    parsed = json.loads(event.tool_calls[0]["function"]["arguments"])
    assert set(parsed) == {"path", "oldString", "newString"}
    assert parsed["newString"] == _ARGS_OBJECT["newString"]


# ---------------------------------------------------------------------------
# Layer 2: a tools turn injects NO structural stop terminator (positive control: json_format does)
# ---------------------------------------------------------------------------


def test_tools_request_has_no_structural_stop_terminator() -> None:
    # A tool turn must not seed json_detected, so the shaper derives no `}`/`]` stop that could halt a
    # streamed tool-call's arguments mid-JSON.
    state = create_interceptor(intent_class="code_edit", has_json_format=False)
    assert interceptor_stop_sequences(state) == []


def test_json_format_request_injects_no_brace_stop() -> None:
    # P2-1/D3: even a genuine JSON-format response gets NO brace terminator — a bare
    # "}" stop halts the provider at the FIRST closing brace of any nested object, so
    # nested response_format JSON came back truncated. The verified-parse client-side
    # close (json_structure_complete) is the only JSON terminator now.
    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    assert interceptor_stop_sequences(state) == []


def test_payload_stop_carveouts_skip_tool_turns() -> None:
    # The payload-prep stop carve-outs (defense-in-depth) are strict no-ops on a tools-bearing payload.
    os.environ["BYTE_STREAM_INTERCEPTOR_STOP_INJECT"] = "1"
    get_settings.cache_clear()
    try:
        payload: dict[str, Any] = {"tools": _tools(), "tool_choice": "auto", "stop": []}
        optimizations: dict[str, Any] = {"has_response_format": True}
        services._apply_output_stop_sequences(payload, optimizations)
        services._apply_interceptor_stop_sequences(payload, optimizations)
        # No structural stop was added by either carve-out.
        assert payload.get("stop") == []
        assert optimizations["output_stop_metrics"]["applied"] == []
        assert optimizations["interceptor_stop_metrics"]["applied"] == []
    finally:
        os.environ.pop("BYTE_STREAM_INTERCEPTOR_STOP_INJECT", None)
        get_settings.cache_clear()


def test_structured_decoding_active_does_not_clobber_tool_turn() -> None:
    # Even in active mode the structured-decoding pass must not force tool_choice or inject a byte_emit
    # tool onto an agentic tool turn.
    os.environ["BYTE_OUTPUT_STRUCTURED_DECODING_MODE"] = "active"
    os.environ["BYTE_AGENTIC_TOOL_CARVEOUT"] = "1"
    get_settings.cache_clear()
    try:
        tools = _tools()
        payload: dict[str, Any] = {"tools": list(tools), "tool_choice": "auto"}
        optimizations: dict[str, Any] = {}
        services._apply_structured_decoding(payload, {"supports_json_schema_strict": True}, optimizations, "structured_output")
        assert optimizations["constrained_decoding_metrics"]["status"] == "agentic_carve_out"
        assert payload["tool_choice"] == "auto"  # not forced to a single function
        assert payload["tools"] == tools  # no byte_emit tool appended
        assert "response_format" not in payload
    finally:
        os.environ.pop("BYTE_OUTPUT_STRUCTURED_DECODING_MODE", None)
        os.environ.pop("BYTE_AGENTIC_TOOL_CARVEOUT", None)
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Layer 1b: the live shaper's structure counter is string-aware (latent-bug hardening)
# ---------------------------------------------------------------------------


def test_structure_counter_ignores_braces_inside_strings() -> None:
    # A JSON object whose ONE string value contains many unbalanced-looking braces/brackets must not
    # close the root until the real closing brace arrives outside the string.
    from byte_stream_interceptor.engine import feed_token

    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    body = '{"code": "if (x) { for (;;) { a[i] = {k: v}; } }"'  # NOTE: root not yet closed
    for i in range(0, len(body), 3):
        feed_token(state, body[i : i + 3])
    # The only real structural opener is the leading {, still unclosed -> depth 1, root not closed.
    assert state.brace_depth == 1
    assert state.json_root_closed is False
    # Now close the real string-free structure.
    feed_token(state, "}")
    assert state.brace_depth == 0
    assert state.json_root_closed is True


def test_structure_counter_handles_escaped_quote_in_string() -> None:
    # An escaped quote inside a string must not prematurely end the string span (so a following brace is
    # still treated as data, not structure).
    from byte_stream_interceptor.engine import feed_token

    state = create_interceptor(intent_class="short_answer", has_json_format=True)
    body = '{"q": "she said \\"} {\\" and left"'  # the } and { live inside the (escaped) string
    for ch in body:
        feed_token(state, ch)
    assert state.brace_depth == 1  # only the leading structural { counts
    assert state.json_root_closed is False


# ---------------------------------------------------------------------------
# Layer 3: end-to-end mixed turn on the maximum preset, live shaper fully on
# ---------------------------------------------------------------------------


def _mixed_turn_stream():
    """A provider generator: leading assistant TEXT that WOULD trip the text terminators (a complete
    JSON-looking blurb + filler), THEN a tool_call whose arguments carry literal braces, THEN finish."""

    async def _gen(payload: dict[str, Any], timeout_seconds: float):
        # Leading text: a self-contained JSON-looking object (would set json_root_closed) followed by a
        # filler phrase (would trip filler) -- either would tear down a non-tool-aware stream early.
        yield ByteNativeDelta(delta='Plan: {"step": "edit the widget file as requested by the user"}. ')
        yield ByteNativeDelta(delta="I hope this helps! Let me know if you have any more questions. ")
        # The tool call arrives only AFTER that text -- it must survive.
        yield ByteNativeDelta(tool_calls=[{"index": 0, "id": "call_e2e", "type": "function", "function": {"name": "edit", "arguments": _ARGS_JSON}}])
        yield ByteNativeDelta(usage={"prompt_tokens": 12, "completion_tokens": 30}, finish_reason="tool_calls", done=True)

    return _gen


def test_e2e_mixed_text_then_tool_call_survives_live_shaper(monkeypatch: Any) -> None:
    for flag in ("BYTE_STREAM_INTERCEPTOR_ENABLED", "BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "BYTE_STREAM_INTERCEPTOR_CANCEL", "BYTE_AGENTIC_TOOL_CARVEOUT"):
        os.environ[flag] = "1"
    os.environ["BYTE_STREAM_INTERCEPTOR_LOOKAHEAD_K"] = "2"  # exercise the lookahead window too
    get_settings.cache_clear()
    monkeypatch.setattr(services, "native_stream", _mixed_turn_stream())
    try:
        with TestClient(create_app()) as client:
            alias_name = f"byte-agentic-{uuid4().hex[:8]}"
            _create_alias(client, alias_name)

            async def collect_events() -> list[dict[str, Any]]:
                async with SessionLocal() as session:
                    request = ChatRequest(
                        model=alias_name,
                        messages=[{"role": "user", "content": "Edit the widget file."}],
                        tools=_tools(),
                        tool_choice="auto",
                        preset="maximum",
                        stream=True,
                    )
                    return [event async for event in services.execute_chat_stream_events(session, request)]

            events = asyncio.run(collect_events())

        # The tool-call block reached the consumer with arguments intact (every key present + parses).
        tool_events = [event for event in events if event.get("tool_calls")]
        assert tool_events, "the tool_calls block was torn down before it was emitted"
        all_calls = [tc for event in tool_events for tc in event["tool_calls"]]
        assert len(all_calls) == 1
        parsed = json.loads(all_calls[0]["function"]["arguments"])
        assert set(parsed) == {"path", "oldString", "newString"}, "tool arguments were truncated"
        assert parsed["newString"] == _ARGS_OBJECT["newString"]

        # The leading text still flowed (shaping kept, only the cancel was suppressed).
        assert any(event.get("delta") for event in events)
        # Terminal event carries the tool_calls finish_reason and no truncation flag.
        done = next(event for event in events if event.get("done"))
        assert str(done["metrics"].get("finish_reason") or "").lower() == "tool_calls"
        assert "byte_truncated" not in done["metrics"]
    finally:
        for flag in ("BYTE_STREAM_INTERCEPTOR_ENABLED", "BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "BYTE_STREAM_INTERCEPTOR_CANCEL", "BYTE_AGENTIC_TOOL_CARVEOUT", "BYTE_STREAM_INTERCEPTOR_LOOKAHEAD_K"):
            os.environ.pop(flag, None)
        get_settings.cache_clear()


def test_e2e_mixed_turn_sse_terminal_finish_reason_is_tool_calls(monkeypatch: Any) -> None:
    # Same mixed turn, but through the SSE byte stream: the terminal frame reports finish_reason
    # tool_calls and the reassembled tool-call arguments parse in the forwarded SSE.
    for flag in ("BYTE_STREAM_INTERCEPTOR_ENABLED", "BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "BYTE_STREAM_INTERCEPTOR_CANCEL", "BYTE_AGENTIC_TOOL_CARVEOUT"):
        os.environ[flag] = "1"
    get_settings.cache_clear()
    monkeypatch.setattr(services, "native_stream", _mixed_turn_stream())
    try:
        with TestClient(create_app()) as client:
            alias_name = f"byte-agentic-{uuid4().hex[:8]}"
            _create_alias(client, alias_name)

            async def collect_bytes() -> bytes:
                async with SessionLocal() as session:
                    request = ChatRequest(
                        model=alias_name,
                        messages=[{"role": "user", "content": "Edit the widget file."}],
                        tools=_tools(),
                        tool_choice="auto",
                        preset="maximum",
                        stream=True,
                    )
                    return b"".join([chunk async for chunk in services.execute_chat_stream(session, request, "byte_compatible")])

            raw = asyncio.run(collect_bytes()).decode()

        frames = [json.loads(line[len("data: "):]) for line in raw.splitlines() if line.startswith("data: ") and not line.endswith("[DONE]")]
        # The tool-call arguments appear in a forwarded chunk and parse with all keys.
        tool_args = [
            tc["function"]["arguments"]
            for frame in frames
            for choice in frame.get("choices", [])
            for tc in (choice.get("delta", {}) or {}).get("tool_calls", []) or []
        ]
        assert tool_args, "no tool_calls frame was forwarded"
        parsed = json.loads(tool_args[0])
        assert set(parsed) == {"path", "oldString", "newString"}
        # Terminal frame finish_reason == tool_calls; no truncation flag in usage.
        terminal = [frame for frame in frames if frame.get("choices") and frame["choices"][0].get("finish_reason")]
        assert terminal
        assert terminal[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert "byte_truncated" not in (terminal[-1].get("usage") or {})
    finally:
        for flag in ("BYTE_STREAM_INTERCEPTOR_ENABLED", "BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "BYTE_STREAM_INTERCEPTOR_CANCEL", "BYTE_AGENTIC_TOOL_CARVEOUT"):
            os.environ.pop(flag, None)
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Never-worse control: a json_object (no tools) turn still stops cleanly over valid JSON
# ---------------------------------------------------------------------------


def _json_only_stream():
    async def _gen(payload: dict[str, Any], timeout_seconds: float):
        # A complete, valid JSON object then more filler tokens the shaper would normally cut. With the
        # interceptor on (no tools), this SHOULD terminate on a clean stop after the JSON closes.
        yield ByteNativeDelta(delta='{"answer": "The capital of France is Paris, which has held that role for centuries.", "confidence": 0.97}')
        yield ByteNativeDelta(delta=" In summary, that is the final answer and there is nothing else to add here at all.")
        yield ByteNativeDelta(usage={"prompt_tokens": 10, "completion_tokens": 40}, finish_reason="stop", done=True)

    return _gen


def test_e2e_json_object_no_tools_still_finishes_stop(monkeypatch: Any) -> None:
    for flag in ("BYTE_STREAM_INTERCEPTOR_ENABLED", "BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "BYTE_STREAM_INTERCEPTOR_CANCEL", "BYTE_AGENTIC_TOOL_CARVEOUT"):
        os.environ[flag] = "1"
    get_settings.cache_clear()
    monkeypatch.setattr(services, "native_stream", _json_only_stream())
    try:
        with TestClient(create_app()) as client:
            alias_name = f"byte-jsononly-{uuid4().hex[:8]}"
            _create_alias(client, alias_name)

            async def collect_events() -> list[dict[str, Any]]:
                async with SessionLocal() as session:
                    request = ChatRequest(
                        model=alias_name,
                        messages=[{"role": "user", "content": "Give the answer as JSON."}],
                        response_format={"type": "json_object"},
                        preset="maximum",
                        stream=True,
                    )
                    return [event async for event in services.execute_chat_stream_events(session, request)]

            events = asyncio.run(collect_events())

        # No tool calls on this turn.
        assert not any(event.get("tool_calls") for event in events)
        # The streamed content up to the cut is valid JSON (the brace-stop optimisation is intact).
        streamed = "".join(str(event.get("delta") or "") for event in events if event.get("delta"))
        head = streamed[: streamed.index("}") + 1] if "}" in streamed else streamed
        assert json.loads(head)["answer"].startswith("The capital of France")
        done = next(event for event in events if event.get("done"))
        # finish_reason is stop (the provider reported stop; not torn into a tool/length state).
        assert str(done["metrics"].get("finish_reason") or "").lower() == "stop"
    finally:
        for flag in ("BYTE_STREAM_INTERCEPTOR_ENABLED", "BYTE_STREAM_INTERCEPTOR_STOP_INJECT", "BYTE_STREAM_INTERCEPTOR_CANCEL", "BYTE_AGENTIC_TOOL_CARVEOUT"):
            os.environ.pop(flag, None)
        get_settings.cache_clear()


def test_tool_only_stream_is_not_rerun_as_completion(monkeypatch: Any) -> None:
    # A pure tool-call stream (no text delta) must NOT be treated as empty and re-run as a non-stream
    # completion; the native stream's empty-stream fallback now counts tool_calls as emitted content.
    calls: list[str] = []

    async def fake_stream(payload: dict[str, Any], timeout_seconds: float):
        calls.append("stream")
        yield ByteNativeDelta(tool_calls=[{"index": 0, "id": "call_only", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}])
        yield ByteNativeDelta(usage={"prompt_tokens": 5, "completion_tokens": 4}, finish_reason="tool_calls", done=True)

    async def fake_complete(payload: dict[str, Any], timeout_seconds: float):
        calls.append("complete")  # must never be reached for a tool-only stream
        raise AssertionError("tool-only stream was re-run as a non-stream completion")

    monkeypatch.setattr(services, "native_stream", fake_stream)
    monkeypatch.setattr(services, "native_complete", fake_complete)
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        alias_name = f"byte-toolonly-{uuid4().hex[:8]}"
        _create_alias(client, alias_name)

        async def collect_events() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[{"role": "user", "content": "Read a.txt"}],
                    tools=_tools(),
                    tool_choice="auto",
                    stream=True,
                )
                return [event async for event in services.execute_chat_stream_events(session, request)]

        events = asyncio.run(collect_events())

    assert "complete" not in calls
    tool_events = [event for event in events if event.get("tool_calls")]
    assert tool_events
    parsed = json.loads(tool_events[0]["tool_calls"][0]["function"]["arguments"])
    assert parsed == {"path": "a.txt"}


def test_cline_failed_command_result_reaches_next_provider_turn(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_stream(payload: dict[str, Any], timeout_seconds: float):
        captured.append(payload)
        yield ByteNativeDelta(delta="The failed command was handled.")
        yield ByteNativeDelta(
            usage={"prompt_tokens": 40, "completion_tokens": 8},
            finish_reason="stop",
            done=True,
        )

    monkeypatch.setattr(services, "native_stream", fake_stream)
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        alias_name = f"byte-cline-{uuid4().hex[:8]}"
        _create_alias(client, alias_name)

        async def collect_events() -> list[dict[str, Any]]:
            async with SessionLocal() as session:
                request = ChatRequest(
                    model=alias_name,
                    messages=[
                        {"role": "system", "content": "Cline harness instructions. " * 40},
                        {"role": "user", "content": "Open Chrome."},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_failed_command",
                                "type": "function",
                                "function": {
                                    "name": "run_commands",
                                    "arguments": '{"commands":["Start-Process chrome"]}',
                                },
                            }],
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_failed_command",
                            "content": '[{"result":"[Command exited with code 1]","error":"Command exited with code 1","success":false}]',
                        },
                    ],
                    tools=[{
                        "type": "function",
                        "function": {
                            "name": "run_commands",
                            "description": "Run shell commands.",
                            "parameters": {
                                "type": "object",
                                "properties": {"commands": {"type": "array", "items": {"type": "string"}}},
                                "required": ["commands"],
                            },
                        },
                    }],
                    tool_choice="auto",
                    preset="maximum",
                    stream=True,
                )
                return [event async for event in services.execute_chat_stream_events(session, request)]

        events = asyncio.run(collect_events())

    assert not [event for event in events if event.get("error")]
    assert "".join(str(event.get("delta") or "") for event in events) == "The failed command was handled."
    assert len(captured) == 1
    provider_messages = captured[0]["messages"]
    assistant = next(item for item in provider_messages if item.get("role") == "assistant" and item.get("tool_calls"))
    tool_result = next(item for item in provider_messages if item.get("role") == "tool")
    assert assistant.get("content") is None
    assert assistant["tool_calls"][0]["id"] == "call_failed_command"
    assert tool_result["tool_call_id"] == "call_failed_command"
    assert "Command exited with code 1" in tool_result["content"]
    assert "prediction" not in captured[0]
    done = next(event for event in events if event.get("done"))
    assert done["metrics"]["status"] == "ok"
    assert done["metrics"]["error_code"] == ""
