from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from byte_api import app as app_module
from byte_api.app import (
    _completion_stream_events,
    _generate_to_chat_request,
    _interactions_to_chat_request,
    _responses_to_chat_request,
)
from byte_api.native_adapters import (
    BYTE_AZURE,
    BYTE_COMPATIBLE,
    BYTE_GENERATIVE,
    _chat_payload,
    _chat_url,
    _compatible_delta,
    provider_request_body,
)
from byte_api.services import _model_fetch_candidates


def test_model_discovery_never_probes_an_unconfigured_endpoint() -> None:
    connection = SimpleNamespace(adapter_profile="byte_compatible")
    settings = SimpleNamespace(
        model_gateway_override_enabled=True,
        model_gateway_compatible_url="https://different-endpoint.test/v1",
        model_gateway_public_probe_enabled=True,
    )
    assert _model_fetch_candidates(
        connection,
        "https://configured-endpoint.test/v1",
        settings,
        "process-only-secret",
    ) == [
        {
            "base_url": "https://configured-endpoint.test/v1",
            "adapter_profile": BYTE_COMPATIBLE,
        }
    ]


def test_native_completions_url_preserves_compatible_and_azure_endpoints() -> None:
    assert _chat_url(
        "https://provider.test/v1",
        BYTE_COMPATIBLE,
        "model-a",
        "secret",
        api_surface="completions",
    ) == "https://provider.test/v1/completions"
    assert _chat_url(
        "https://resource.test/openai/deployments/model-a",
        BYTE_AZURE,
        "model-a",
        "secret",
        api_surface="completions",
    ).startswith("https://resource.test/openai/deployments/model-a/completions?api-version=")


def test_gemini_interactions_preserves_native_fields_and_contract() -> None:
    raw = {
        "model": "gemini-3.5-flash",
        "input": "continue",
        "previous_interaction_id": "v1_previous",
        "background": True,
        "store": True,
        "custom_future_field": {"enabled": True},
    }
    request = _interactions_to_chat_request(raw)
    assert request.byte_native_payload == raw
    payload = {
        "adapter_profile": BYTE_GENERATIVE,
        "endpoint_url": "https://generativelanguage.googleapis.com/v1beta",
        "secret_key": "secret",
        "model_ref": "gemini-3.5-flash",
        "native_api_surface": "interactions",
        "native_request_body": raw,
        "messages": [
            message.model_dump(exclude_none=True) for message in request.messages
        ],
    }
    body = provider_request_body(payload)
    assert body["previous_interaction_id"] == "v1_previous"
    assert body["background"] is True
    assert body["store"] is True
    assert body["custom_future_field"] == {"enabled": True}
    assert _chat_url(
        payload["endpoint_url"],
        BYTE_GENERATIVE,
        payload["model_ref"],
        payload["secret_key"],
        api_surface="interactions",
    ) == "https://generativelanguage.googleapis.com/v1beta/interactions?key=secret"


def test_gemini_generate_content_preserves_raw_body_and_tool_pairing() -> None:
    raw = {
        "systemInstruction": {"parts": [{"text": "Keep exact paths."}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": "Read C:/work/file.py"}],
            },
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "call-shell",
                            "name": "run_commands",
                            "args": {"command": "exit 1"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call-shell",
                            "name": "run_commands",
                            "response": {"exit_code": 1},
                        }
                    }
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "run_commands",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                        },
                    }
                ]
            }
        ],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 64},
        "safetySettings": [{"category": "test", "threshold": "off"}],
    }
    request = _generate_to_chat_request("model-a", raw, stream=False)
    assert request.byte_native_payload == raw
    assert request.messages[3].tool_call_id == "call-shell"
    assert request.tools and request.tools[0]["function"]["name"] == "run_commands"
    payload = {
        "adapter_profile": BYTE_GENERATIVE,
        "endpoint_url": "https://generativelanguage.googleapis.com/v1beta",
        "secret_key": "secret",
        "model_ref": "provider-model-a",
        "native_api_surface": "generate",
        "native_inbound_surface": "generate",
        "native_request_body": raw,
        "messages": [
            message.model_dump(exclude_none=True) for message in request.messages
        ],
        "tools": request.tools,
    }
    assert provider_request_body(payload) == raw
    cached = provider_request_body(
        {
            **payload,
            "cached_content_name": "cachedContents/byte-test",
            "gemini_cached_system_and_tools": True,
        }
    )
    assert cached["cachedContent"] == "cachedContents/byte-test"
    assert "systemInstruction" not in cached
    assert "tools" not in cached
    assert cached["safetySettings"] == raw["safetySettings"]


@pytest.mark.parametrize(
    "prompt",
    [
        "plain prompt",
        [101, 102, 103],
        ["first", "second"],
        [[101, 102], [103, 104]],
    ],
)
def test_native_completions_body_preserves_prompt_shape(prompt: object) -> None:
    body = provider_request_body(
        {
            "adapter_profile": BYTE_COMPATIBLE,
            "model_ref": "model-a",
            "native_api_surface": "completions",
            "prompt": prompt,
            "messages": [{"role": "user", "content": "synthetic validation turn"}],
            "temperature": 0.2,
            "max_tokens": 77,
            "stop": ["END"],
            "n": 2,
            "logprobs": True,
            "user": "request-owner",
        },
        stream=True,
    )
    assert body == {
        "model": "model-a",
        "prompt": prompt,
        "temperature": 0.2,
        "max_tokens": 77,
        "stream": True,
        "stop": ["END"],
        "n": 2,
        "logprobs": True,
        "user": "request-owner",
    }


def test_completion_stream_delta_preserves_all_choice_indexes() -> None:
    event = _compatible_delta(
        {
            "choices": [
                {"index": 0, "text": "zero", "finish_reason": None},
                {"index": 1, "text": "one", "finish_reason": "stop"},
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }
    )
    assert event.delta == "zero"
    assert [(choice["index"], choice["delta"]["content"]) for choice in event.choices] == [
        (0, "zero"),
        (1, "one"),
    ]


def test_completion_sse_uses_text_completion_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_events(*args: Any, **kwargs: Any):
        _ = (args, kwargs)
        yield {
            "choices": [
                {"index": 0, "delta": {"content": "a"}, "finish_reason": None},
                {"index": 1, "delta": {"content": "b"}, "finish_reason": None},
            ]
        }
        yield {
            "done": True,
            "metrics": {
                "tokens_in": 4,
                "tokens_out": 2,
                "finish_reason": "stop",
                "selected_alias": "model-a",
            },
        }

    monkeypatch.setattr(app_module, "execute_chat_stream_events", fake_events)
    request = _responses_to_chat_request({"model": "model-a", "input": "prompt"})

    async def collect() -> list[bytes]:
        return [chunk async for chunk in _completion_stream_events(None, request, 1)]  # type: ignore[arg-type]

    frames = asyncio.run(collect())
    decoded = [chunk.decode() for chunk in frames]
    assert all('"object": "text_completion"' in frame for frame in decoded[:-1])
    assert '"index": 0, "text": "a"' in decoded[0]
    assert '"index": 1, "text": "b"' in decoded[0]
    assert decoded[-1] == "data: [DONE]\n\n"


def test_responses_preserves_parallel_tools_and_failed_tool_outputs() -> None:
    request = _responses_to_chat_request(
        {
            "model": "model-a",
            "instructions": "Keep tool results exact.",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Open Chrome."}]},
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "run_commands",
                    "arguments": '{"command":"Start-Process chrome"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call-1",
                    "output": "Error: BYTE_NATIVE_UNAVAILABLE",
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "run_commands",
                    "description": "Run a command",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                        },
                    },
                },
            ],
            "parallel_tool_calls": True,
        }
    )
    assert request.parallel_tool_calls is True
    assert [tool["function"]["name"] for tool in request.tools or []] == [
        "run_commands",
        "read_file",
    ]
    assert request.messages[-2].tool_calls[0]["id"] == "call-1"
    assert request.messages[-1].tool_call_id == "call-1"
    assert request.messages[-1].content == "Error: BYTE_NATIVE_UNAVAILABLE"


@pytest.mark.parametrize(
    ("tool", "code"),
    [
        ({"type": "function", "description": "missing name"}, "BYTE_RESPONSES_TOOL_INVALID"),
    ],
)
def test_responses_rejects_capabilities_it_cannot_preserve(tool: dict[str, Any], code: str) -> None:
    with pytest.raises(ValueError, match=code):
        _responses_to_chat_request({"model": "model-a", "input": "prompt", "tools": [tool]})


def test_responses_preserves_native_built_in_tools() -> None:
    request = _responses_to_chat_request(
        {"model": "model-a", "input": "search", "tools": [{"type": "web_search"}]}
    )
    assert request.tools == [{"type": "web_search"}]
    assert request.byte_native_payload["tools"] == [{"type": "web_search"}]


def test_unknown_compatible_hosts_receive_only_caller_supplied_stream_options() -> None:
    plain = _chat_payload(
        {
            "endpoint_url": "https://api.deepseek.com/v1",
            "model_ref": "deepseek-chat",
            "messages": [{"role": "user", "content": "hello"}],
        },
        stream=True,
    )
    assert "stream_options" not in plain
    explicit = _chat_payload(
        {
            "endpoint_url": "https://provider.test/v1",
            "model_ref": "model-a",
            "messages": [{"role": "user", "content": "hello"}],
            "stream_options": {"include_usage": True},
        },
        stream=True,
    )
    assert explicit["stream_options"] == {"include_usage": True}


def test_response_tool_fragment_json_remains_parseable() -> None:
    request = _responses_to_chat_request(
        {
            "model": "model-a",
            "input": [
                {"role": "user", "content": "Run the tool."},
                {
                    "type": "function_call",
                    "call_id": "call-json",
                    "name": "shell",
                    "arguments": json.dumps({"command": "exit 1"}),
                },
                {
                    "type": "function_call_output",
                    "call_id": "call-json",
                    "output": "Command exited with code 1",
                },
            ],
        }
    )
    arguments = request.messages[-2].tool_calls[0]["function"]["arguments"]
    assert json.loads(arguments) == {"command": "exit 1"}
