"""P1-B: streaming tool calls for the Anthropic Messages and Gemini Generative dialects.

The stateful Messages translator reassembles a tool call that arrives across
content_block_start + input_json_delta + content_block_stop; the stateless Gemini
delta surfaces a functionCall part directly. Mixed text+tool both flow, and two
concurrent translator states stay independent.
"""

from __future__ import annotations

import json

from byte_api.native_adapters import (
    BYTE_GENERATIVE,
    _generate_delta,
    _MessagesStreamState,
)


def _feed(state: _MessagesStreamState, payload: dict) -> list[dict]:
    """Feed one Anthropic SSE payload and return the tool_calls it emitted."""
    return list(state.feed(payload).tool_calls)


def test_messages_stream_reassembles_tool_call() -> None:
    state = _MessagesStreamState()
    # content_block_start records id+name, no tool_call yet.
    assert _feed(state, {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather"}}) == []
    # input_json_delta fragments accumulate, still no tool_call.
    assert _feed(state, {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}}) == []
    assert _feed(state, {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'}}) == []
    # content_block_stop emits the complete OpenAI-shape tool_call.
    calls = _feed(state, {"type": "content_block_stop", "index": 0})
    assert len(calls) == 1
    call = calls[0]
    assert call["index"] == 0
    assert call["id"] == "toolu_1"
    assert call["type"] == "function"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


def test_messages_stream_finish_reason_from_message_delta() -> None:
    state = _MessagesStreamState()
    event = state.feed({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}})
    assert event.finish_reason == "tool_use"
    assert int(event.usage.get("tokens_out") or 0) == 7


def test_messages_stream_text_delta_still_flows() -> None:
    state = _MessagesStreamState()
    # A text content block: text_delta yields text, no tool_calls.
    state.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    event = state.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}})
    assert event.delta == "Hello"
    assert event.tool_calls == []


def test_messages_stream_mixed_text_and_tool() -> None:
    state = _MessagesStreamState()
    # Block 0: text.
    state.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    text_event = state.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me check. "}})
    assert text_event.delta == "Let me check. "
    state.feed({"type": "content_block_stop", "index": 0})
    # Block 1: tool_use.
    state.feed({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_9", "name": "lookup"}})
    state.feed({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"q":"x"}'}})
    calls = list(state.feed({"type": "content_block_stop", "index": 1}).tool_calls)
    assert len(calls) == 1
    assert calls[0]["index"] == 1
    assert calls[0]["function"]["name"] == "lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"q": "x"}


def test_two_concurrent_messages_streams_keep_independent_state() -> None:
    a = _MessagesStreamState()
    b = _MessagesStreamState()
    a.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "a_tool", "name": "alpha"}})
    b.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "b_tool", "name": "beta"}})
    a.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a":1}'}})
    b.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"b":2}'}})
    a_calls = list(a.feed({"type": "content_block_stop", "index": 0}).tool_calls)
    b_calls = list(b.feed({"type": "content_block_stop", "index": 0}).tool_calls)
    assert a_calls[0]["id"] == "a_tool" and json.loads(a_calls[0]["function"]["arguments"]) == {"a": 1}
    assert b_calls[0]["id"] == "b_tool" and json.loads(b_calls[0]["function"]["arguments"]) == {"b": 2}


def test_gemini_generate_delta_surfaces_tool_call() -> None:
    chunk = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "search", "args": {"query": "weather"}}},
                    ]
                }
            }
        ]
    }
    event = _generate_delta(chunk)
    assert len(event.tool_calls) == 1
    call = event.tool_calls[0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "search"
    assert json.loads(call["function"]["arguments"]) == {"query": "weather"}


def test_gemini_generate_delta_text_only_has_no_tool_calls() -> None:
    chunk = {"candidates": [{"content": {"parts": [{"text": "plain answer"}]}}]}
    event = _generate_delta(chunk)
    assert event.delta == "plain answer"
    assert event.tool_calls == []


def test_extract_tool_calls_gemini_profile_constant_exists() -> None:
    # Guard the contract used by _generate_delta (profile sentinel must stay importable).
    assert BYTE_GENERATIVE == "byte_generative"
