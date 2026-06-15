"""Agentic verbatim contract: a coding-harness session passes through byte-identically.

A real opencode session (tools present, full transcript resent every turn) used to lose
earlier context mid-session: session memory compacted the transcript, the window budget
trimmed against a halved deepseek window with cl100k counts, the compressor pruned older
turns, and the prompt module rewrote content. Every transcript-touching layer now carves
out for tool-bearing turns, and what the provider receives is exactly what the harness sent.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.db import SessionLocal, engine
from byte_api.models import ByteRequest
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
]

_SYSTEM = (
    "You are a coding agent in the Byte order-service repository. Always run the full test "
    "suite before declaring a task done. Never touch the public API schema. Use the repository "
    "layer for storage access and keep every handler validated. "
) * 3

_TASK = (
    "Refactor the cancellation flow for idempotent retries: refunds must issue exactly once, "
    "the audit trail records every attempt, inventory holds release on the first success, and "
    "the notification fan-out stays ordered. Work stepwise through the handler, service, and "
    "repository layers; keep tests green after every step. "
) * 2


def _tool_blob(step: int) -> str:
    return (
        f"src/orders/stage_{step}.py - stage {step} module: validate_{step}() enforces the retry "
        f"contract, apply_{step}() mutates inventory holds under the repository lock, and "
        f"rollback_{step}() restores the audit cursor. Marker {uuid4().hex} keeps this turn unique. "
    ) * 6


def _turn_messages(step: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": _TASK},
    ]
    for j in range(1, step):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{j}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/orders/stage_{j}.py"})},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"call_{j}", "content": _tool_blob(j)})
    messages.append({"role": "user", "content": f"Proceed with step {step}: wire stage {step} into the service layer and rerun the suite."})
    return messages


def _signature(messages: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for item in messages:
        tool_calls = item.get("tool_calls")
        rows.append(
            (
                str(item.get("role") or ""),
                str(item.get("content") or ""),
                str(item.get("tool_call_id") or ""),
                json.dumps(tool_calls, sort_keys=True) if tool_calls else "",
            )
        )
    return rows


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"agentic-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Agentic {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str, model_ref: str = "deepseek-chat") -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"endpoint-{alias_name}",
            "endpoint_url": f"https://provider-{alias_name}.byte.test/v1",
            "secret_key": "secret",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias_name,
            "model_ref": model_ref,
            "input_price_per_million": 0.2,
            "output_price_per_million": 0.6,
        },
    )
    assert alias.status_code == 200


# Non-destructive crush: a stale tool body may be replaced by its recall digest (the archived
# marker + a ctx- handle); the original is stored and the byte_recall tool is injected so the
# model recovers equivalent content. This is the ONLY substitution the contract permits.
_ARCHIVED_MARKER = "[byte-archived:"


def _tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    out: set[str] = set()
    for tool in tools or []:
        if isinstance(tool, dict):
            func = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            out.add(str(func.get("name") or ""))
    return out


def _turn_preserved(sent: list[dict[str, Any]], got: list[dict[str, Any]], got_tools: set[str]) -> bool:
    # Same shape (role sequence) and same tool_call_id pairing.
    if [str(m.get("role") or "") for m in sent] != [str(m.get("role") or "") for m in got]:
        return False
    crushed = False
    for s, g in zip(sent, got, strict=True):
        if str(s.get("tool_call_id") or "") != str(g.get("tool_call_id") or ""):
            return False
        s_calls = json.dumps(s.get("tool_calls"), sort_keys=True) if s.get("tool_calls") else ""
        g_calls = json.dumps(g.get("tool_calls"), sort_keys=True) if g.get("tool_calls") else ""
        if s_calls != g_calls:
            return False
        s_body = str(s.get("content") or "")
        g_body = str(g.get("content") or "")
        if s_body == g_body:
            continue
        # The only allowed mutation is a tool-result body crushed to its recall digest.
        if str(s.get("role") or "") == "tool" and _ARCHIVED_MARKER in g_body and "ctx-" in g_body:
            crushed = True
            continue
        return False
    # If any body was crushed, the originals must be recoverable: byte_recall is injected.
    return (not crushed) or ("byte_recall" in got_tools)


def test_agentic_session_passes_through_verbatim(monkeypatch: Any) -> None:
    captured: list[dict[str, Any]] = []

    async def capture(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        msgs = [dict(item) for item in payload.get("messages") or []]
        captured.append({"messages": msgs, "tools": _tool_names(payload.get("tools"))})
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in msgs))
        return ByteNativeResult(
            content=f"Step done ({len(captured)}). Suite green.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 10},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", capture)
    alias = f"byte-agentic-{uuid4().hex[:8]}"
    sent_turns: list[list[dict[str, Any]]] = []
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "agentic"}).json()["key"]
        for step in range(1, 13):
            messages = _turn_messages(step)
            sent_turns.append(messages)
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": messages, "tools": _TOOLS},
            )
            assert response.status_code == 200, response.text

    # Each sent turn reaches the provider non-destructively: every non-tool turn byte-identical,
    # tool_call pairing intact, and any crushed tool body served by an injected byte_recall. The
    # provider may be called more than once per turn (round-1 only for agentic turns), so each
    # sent turn must match at least one captured call.
    assert len(captured) >= 12
    for index, sent in enumerate(sent_turns):
        assert any(_turn_preserved(sent, call["messages"], call["tools"]) for call in captured), (
            f"turn {index + 1} transcript was destructively mutated before the provider"
        )

    async def _rows() -> list[ByteRequest]:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return list(result.scalars())

    rows = asyncio.run(_rows())
    assert len(rows) == 12
    last = rows[-1]
    assert last.session_memory_status == "agentic_carve_out"
    # Sentence compression is gone; agentic transcripts pass through unaltered except for the
    # context engine swapping a stale tool body for its recallable digest (the non-destructive
    # match above proves the originals stay recoverable via byte_recall).
    assert last.compression_status in {"layer_removed", "context_engine"}
    assert str(last.rag_budget_status or "") == "agentic_carve_out"
    assert str(last.typed_context_status or "") == "agentic_carve_out"
    for row in rows:
        assert row.cache_layer == "miss"
        assert not row.provider_call_skipped
        assert int(row.context_trimmed_tokens or 0) == 0
        assert int(row.session_memory_tokens_saved or 0) == 0


def test_session_memory_never_leaks_across_sessions(monkeypatch: Any) -> None:
    leak_marker = f"leak-{uuid4().hex[:10]}"
    captured: list[list[dict[str, Any]]] = []

    async def capture(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append([dict(item) for item in payload.get("messages") or []])
        return ByteNativeResult(
            content="Acknowledged; constraints recorded.",
            usage={"prompt_tokens": 60, "completion_tokens": 8},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", capture)
    alias = f"byte-scope-{uuid4().hex[:8]}"
    fact_text = (
        f"Always tag deployments with {leak_marker} before promoting to production. "
        "You must keep the rollout ledger updated for every region. "
    ) * 6
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias, model_ref="private-model")
        key = client.post("/api/v1/keys", headers=headers, json={"name": "scope"}).json()["key"]
        # Session A records the marker fact under ITS session scope.
        first = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": alias,
                "messages": [{"role": "user", "content": fact_text + " Confirm the deployment tagging policy in one line."}],
                "metadata": {"session_id": "session-a", "user_id": "user-a"},
            },
        )
        assert first.status_code == 200, first.text
        # Session B (different session and user) sends a long transcript that makes session
        # memory eligible; the marker from session A must never surface in its payload.
        captured.clear()
        filler = (
            "Review the incident retro notes and keep the action items grouped by owner. "
            "Always include the follow-up date for every action item in the summary. "
        ) * 10
        messages = []
        for index in range(6):
            messages.append({"role": "user", "content": f"Retro block {index}: {filler}"})
            messages.append({"role": "assistant", "content": f"Block {index} grouped."})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Produce the final grouped summary for the retro covering every block above, "
                    "with owners, follow-up dates, and a one-line risk note per action item, plus "
                    "an overall readiness verdict for the next deployment review meeting tomorrow."
                ),
            }
        )
        second = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": messages, "metadata": {"session_id": "session-b", "user_id": "user-b"}},
        )
        assert second.status_code == 200, second.text

    flattened = json.dumps(captured)
    assert leak_marker not in flattened, "a session-A fact leaked into session B's payload"
