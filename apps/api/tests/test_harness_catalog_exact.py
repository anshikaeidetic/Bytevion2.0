from __future__ import annotations

import json

from byte_api.app import anthropic_to_chat_request
from byte_api.harness_catalog import (
    HARNESS_BY_KEY,
    HARNESS_CATALOG,
    catalog_payload,
    is_supported_harness,
    render_configuration,
)
from byte_api.schemas import ChatRequest


def test_catalog_contains_53_unique_harnesses() -> None:
    assert len(HARNESS_CATALOG) == 53
    assert len(HARNESS_BY_KEY) == 53
    assert len({item.key for item in HARNESS_CATALOG}) == 53
    assert {"cline", "opencode", "cursor", "aider", "openai", "anthropic"}.issubset(
        HARNESS_BY_KEY
    )
    assert len(catalog_payload()) == 53


def test_every_harness_configuration_is_complete_and_secret_safe() -> None:
    for definition in HARNESS_CATALOG:
        selected, rendered = render_configuration(
            definition.key,
            base_url="https://admin.bytevion.com/",
            api_key="BYTE_API_KEY",
            model="byte-model",
        )
        assert selected is definition
        assert rendered.endswith("\n")
        assert "https://admin.bytevion.com" in rendered
        assert "BYTE_API_KEY" in rendered or any(
            "key" in instruction.lower() for instruction in definition.instructions
        )
        assert "byte-model" in rendered
        assert "{base_url}" not in rendered
        assert "{api_key}" not in rendered
        assert "{model}" not in rendered
        assert definition.file_name.startswith("byte-")
        assert definition.instructions
        if definition.content_type == "application/json":
            assert isinstance(json.loads(rendered), dict)


def test_every_harness_protocol_replays_into_a_gateway_request() -> None:
    for definition in HARNESS_CATALOG:
        if definition.protocol == "messages":
            request = anthropic_to_chat_request(
                {
                    "model": "byte-model",
                    "messages": [{"role": "user", "content": "Run the task."}],
                    "max_tokens": 128,
                    "tools": [
                        {
                            "name": "shell",
                            "description": "Run a command",
                            "input_schema": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                            },
                        }
                    ],
                }
            )
        else:
            request = ChatRequest(
                model="byte-model",
                messages=[{"role": "user", "content": "Run the task."}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "parameters": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                            },
                        },
                    }
                ],
            )
        assert request.model == "byte-model"
        assert request.messages[-1].role == "user"
        assert request.tools


def test_harness_lookup_is_normalized_and_unknown_values_are_rejected() -> None:
    assert is_supported_harness(" CLINE ")
    assert not is_supported_harness("missing-harness")
