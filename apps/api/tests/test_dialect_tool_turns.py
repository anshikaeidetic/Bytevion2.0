"""Dialect tool-turn fidelity (Fix 2).

The OpenAI-dialect builder already ran the pairing normalizer; the messages and generative
dialects flattened tool transcripts to plain text instead — assistant tool_calls turns became
EMPTY assistant turns (rejected upstream) and tool answers lost their call binding. These tests
lock the converted shapes:

* messages dialect: assistant tool_calls -> ``tool_use`` content blocks; tool answers -> user
  ``tool_result`` blocks; consecutive same-role turns merged with tool_result blocks first;
  empty assistant turns dropped; orphan tool turns dropped by the normalizer.
* generative dialect: assistant tool_calls -> ``functionCall`` parts on role "model"; tool
  answers -> ``functionResponse`` parts keyed by FUNCTION NAME (the synthetic ``call_N`` ids
  never reach the provider); consecutive same-role turns parts-merged.
* the two flattening builders (cohere/bedrock dialects) get the safety pass: normalizer +
  empty-assistant drop + same-role merge.
* execute path: a request with a tool transcript on a byte_messages connection reaches the
  provider with the converted body (captured via a ``_request_json`` stub).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import byte_api.native_adapters as na
from byte_api.app import create_app
from byte_api.db import SessionLocal
from fastapi.testclient import TestClient

TOOL_TRANSCRIPT: list[dict[str, Any]] = [
    {"role": "system", "content": "be terse"},
    {"role": "user", "content": "look up the answer"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "result text"},
    {"role": "user", "content": "now answer"},
]


# ---------------------------------------------------------------------------
# _tool_call_specs
# ---------------------------------------------------------------------------

def test_tool_call_specs_decodes_arguments() -> None:
    specs = na._tool_call_specs({
        "role": "assistant",
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"k": 1}'}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "not json"}},
            {"type": "function", "function": {"name": "h"}},
            "junk",
        ],
    })
    assert specs[0] == {"id": "a", "name": "f", "input": {"k": 1}}
    assert specs[1] == {"id": "b", "name": "g", "input": {"raw_arguments": "not json"}}
    # Missing id falls back to a positional synthetic; missing arguments -> empty input.
    assert specs[2]["id"] == "call_2"
    assert specs[2] == {"id": "call_2", "name": "h", "input": {}}
    assert len(specs) == 3
    assert na._tool_call_specs({"role": "assistant"}) == []
    assert na._tool_call_specs({"role": "assistant", "tool_calls": None}) == []


# ---------------------------------------------------------------------------
# messages dialect
# ---------------------------------------------------------------------------

def test_messages_payload_converts_tool_turns_natively() -> None:
    body = na._messages_payload(TOOL_TRANSCRIPT, {}, "msgs-model-1")
    roles = [m["role"] for m in body["messages"]]
    assert "tool" not in roles
    # user -> assistant(tool_use) -> user(tool_result + trailing text merged)
    assert roles == ["user", "assistant", "user"]
    assistant = body["messages"][1]
    assert isinstance(assistant["content"], list)
    tool_use = [b for b in assistant["content"] if b.get("type") == "tool_use"]
    assert tool_use == [{"type": "tool_use", "id": "call_1", "name": "lookup", "input": {"q": "x"}}]
    # No empty text block alongside the tool_use (the assistant turn had no text).
    assert all(b.get("type") == "tool_use" for b in assistant["content"])
    final_user = body["messages"][2]
    assert isinstance(final_user["content"], list)
    # tool_result leads the merged user turn; the next user text follows it.
    assert final_user["content"][0] == {"type": "tool_result", "tool_use_id": "call_1", "content": "result text"}
    assert final_user["content"][1] == {"type": "text", "text": "now answer"}
    assert body["system"] == "be terse"


def test_messages_payload_keeps_assistant_text_before_tool_use() -> None:
    body = na._messages_payload(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "let me check", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "r"},
        ],
        {},
        "msgs-model-1",
    )
    assistant = body["messages"][1]
    assert assistant["content"][0] == {"type": "text", "text": "let me check"}
    assert assistant["content"][1]["type"] == "tool_use"


def test_messages_payload_parallel_results_land_in_one_user_turn() -> None:
    body = na._messages_payload(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "ra"},
            {"role": "tool", "tool_call_id": "b", "content": "rb"},
        ],
        {},
        "msgs-model-1",
    )
    # Both results must arrive in the SINGLE user turn after the assistant tool_use turn.
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    results = [b for b in body["messages"][2]["content"] if b.get("type") == "tool_result"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


def test_messages_payload_drops_orphan_tool_and_empty_assistant() -> None:
    body = na._messages_payload(
        [
            {"role": "tool", "tool_call_id": "ghost", "content": "leaked"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "again"},
        ],
        {},
        "msgs-model-1",
    )
    # The orphan tool turn and the empty assistant turn are gone; the two user turns merge.
    assert [m["role"] for m in body["messages"]] == ["user"]
    texts = [b["text"] for b in body["messages"][0]["content"] if b.get("type") == "text"]
    assert texts == ["hi", "again"]


def test_messages_payload_plain_transcript_unchanged() -> None:
    body = na._messages_payload(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "more"},
        ],
        {},
        "msgs-model-1",
    )
    assert body["messages"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "more"},
    ]


# ---------------------------------------------------------------------------
# generative dialect
# ---------------------------------------------------------------------------

def test_generate_payload_converts_tool_turns_natively() -> None:
    body = na._generate_payload(TOOL_TRANSCRIPT, {})
    roles = [c["role"] for c in body["contents"]]
    assert roles == ["user", "model", "user"]
    model_turn = body["contents"][1]
    assert model_turn["parts"] == [{"functionCall": {"name": "lookup", "args": {"q": "x"}}}]
    final_user = body["contents"][2]
    # functionResponse keyed by NAME (the synthetic call_1 id never reaches the provider) and the
    # trailing user text parts-merged into the same turn.
    assert final_user["parts"][0] == {"functionResponse": {"name": "lookup", "response": {"result": "result text"}}}
    assert final_user["parts"][1] == {"text": "now answer"}
    assert "call_1" not in json.dumps(body)


def test_generate_payload_json_tool_answer_passes_through_as_object() -> None:
    body = na._generate_payload(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"value": 7}'},
        ],
        {},
    )
    response = body["contents"][2]["parts"][0]["functionResponse"]["response"]
    assert response == {"value": 7}


def test_generate_payload_drops_orphan_tool_and_empty_model_turn() -> None:
    body = na._generate_payload(
        [
            {"role": "tool", "tool_call_id": "ghost", "content": "leaked"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "again"},
        ],
        {},
    )
    assert [c["role"] for c in body["contents"]] == ["user"]
    assert body["contents"][0]["parts"] == [{"text": "hi"}, {"text": "again"}]


def test_generate_payload_plain_transcript_unchanged() -> None:
    body = na._generate_payload(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
        {"temperature": 0.3},
    )
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"text": "hi"}]},
    ]
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"


# ---------------------------------------------------------------------------
# safety pass on the two flattening builders
# ---------------------------------------------------------------------------

def test_cohere_payload_safety_pass_drops_empty_assistant_and_merges() -> None:
    body = na._cohere_payload(TOOL_TRANSCRIPT, {}, "model-x")
    roles = [m["role"] for m in body["messages"]]
    # The tool_calls-only assistant turn flattens to empty -> dropped; the flattened tool answer
    # and both user texts merge into valid role runs (no consecutive duplicates).
    assert all(role in {"system", "user", "assistant"} for role in roles)
    assert all(not (roles[i] == roles[i + 1] != "system") for i in range(len(roles) - 1))
    assert all(m["content"].strip() for m in body["messages"] if m["role"] == "assistant")
    joined_users = "\n".join(m["content"] for m in body["messages"] if m["role"] == "user")
    assert "result text" in joined_users
    assert "now answer" in joined_users


def test_cohere_payload_drops_orphan_tool_turn() -> None:
    body = na._cohere_payload(
        [
            {"role": "tool", "tool_call_id": "ghost", "content": "leaked"},
            {"role": "user", "content": "hi"},
        ],
        {},
        "model-x",
    )
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_bedrock_payload_safety_pass_keeps_roles_alternating() -> None:
    body = na._bedrock_payload(TOOL_TRANSCRIPT, {})
    roles = [m["role"] for m in body["messages"]]
    # Converse requires strictly alternating user/assistant turns.
    assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))
    assert all(m["content"] for m in body["messages"])
    merged_user_texts = [blk["text"] for m in body["messages"] if m["role"] == "user" for blk in m["content"]]
    assert "result text" in merged_user_texts
    assert "now answer" in merged_user_texts
    assert body["system"] == [{"text": "be terse"}]


def test_bedrock_payload_drops_empty_assistant() -> None:
    body = na._bedrock_payload(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "again"},
        ],
        {},
    )
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert body["messages"][0]["content"] == [{"text": "hi"}, {"text": "again"}]


# ---------------------------------------------------------------------------
# execute path: byte_messages connection, provider body captured via _request_json
# ---------------------------------------------------------------------------

def _signup(client: TestClient, slug: str) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    r = client.post("/api/v1/auth/signup", json={"email": f"{slug}-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Dialect {slug} {suffix}"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()


def test_execute_path_messages_dialect_carries_native_tool_turns(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_request_json(method: str, url: str, *, headers: dict[str, str] | None = None, payload: dict[str, Any] | None = None, timeout_seconds: float = 60.0, **_extra: Any) -> Any:
        if method == "POST" and url.endswith("/messages"):
            captured["url"] = url
            captured["body"] = payload
        return {
            "id": "msg-1",
            "model": "msgs-model-1",
            "content": [{"type": "text", "text": "the looked-up answer"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 30, "output_tokens": 6},
        }

    monkeypatch.setattr(na, "_request_json", fake_request_json)

    with TestClient(create_app()) as client:
        headers, auth = _signup(client, "msgs")
        org_id = int(auth["org"]["id"])

        async def _seed() -> str:
            async with SessionLocal() as session:
                from byte_api.services import create_alias, create_endpoint
                ep = await create_endpoint(session, f"msgs-{uuid4().hex[:6]}", "https://messages.byte.invalid/v1", "secret-key", "byte_messages", org_id=org_id)
                alias = f"msgs-alias-{uuid4().hex[:6]}"
                await create_alias(session, ep.id, alias, "msgs-model-1", 3.0, 15.0, org_id=org_id)
                return alias

        alias = asyncio.run(_seed())
        key = client.post("/api/v1/keys", headers=headers, json={"name": "dialect"}).json()["key"]

        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias,
                "messages": TOOL_TRANSCRIPT,
                "tools": [{"type": "function", "function": {"name": "lookup", "description": "look things up", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}],
            },
        )
        assert resp.status_code == 200, resp.text
        assert "the looked-up answer" in resp.json()["choices"][0]["message"]["content"]

    body = captured.get("body")
    assert body is not None, "provider request was never captured"
    assert captured["url"].endswith("/messages")
    roles = [m["role"] for m in body["messages"]]
    assert "tool" not in roles
    # The assistant tool turn reached the provider as a tool_use block...
    tool_use_blocks = [
        block
        for message in body["messages"]
        if message["role"] == "assistant" and isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "tool_use"
    ]
    assert any(block["id"] == "call_1" and block["name"] == "lookup" for block in tool_use_blocks), body["messages"]
    # ...and the tool answer as a user tool_result bound to that id, with no empty assistant turn.
    tool_results = [
        block
        for message in body["messages"]
        if message["role"] == "user" and isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "tool_result"
    ]
    assert any(block["tool_use_id"] == "call_1" for block in tool_results), body["messages"]
    for message in body["messages"]:
        if message["role"] != "assistant":
            continue
        content = message["content"]
        assert content, "empty assistant turn reached the provider"
    # The converted tool definitions rode along in the native shape.
    assert any(tool.get("name") == "lookup" and "input_schema" in tool for tool in body.get("tools") or [])
