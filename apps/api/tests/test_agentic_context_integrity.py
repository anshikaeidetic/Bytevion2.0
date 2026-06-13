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


def test_agentic_session_passes_through_verbatim(monkeypatch: Any) -> None:
    captured: list[list[dict[str, Any]]] = []

    async def capture(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        captured.append([dict(item) for item in payload.get("messages") or []])
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in payload.get("messages") or []))
        return ByteNativeResult(
            content=f"Step done ({len(captured)}). Suite green.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 10},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", capture)
    alias = f"byte-agentic-{uuid4().hex[:8]}"
    sent_signatures: list[list[tuple[Any, ...]]] = []
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "agentic"}).json()["key"]
        for step in range(1, 13):
            messages = _turn_messages(step)
            sent_signatures.append(_signature(messages))
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": messages, "tools": _TOOLS},
            )
            assert response.status_code == 200, response.text

    # Every provider call saw the transcript byte-identically as the harness sent it. The
    # provider may be called more than once per turn (round-1 only for agentic turns), so
    # match each sent turn against the calls in order.
    assert len(captured) >= 12
    captured_signatures = [_signature(item) for item in captured]
    for index, sent in enumerate(sent_signatures):
        assert sent in captured_signatures, f"turn {index + 1} transcript was mutated before the provider"

    async def _rows() -> list[ByteRequest]:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return list(result.scalars())

    rows = asyncio.run(_rows())
    assert len(rows) == 12
    last = rows[-1]
    assert last.session_memory_status == "agentic_carve_out"
    # Sentence compression is gone; agentic transcripts pass verbatim unless the context
    # engine replaced a stale tool body with its recallable digest (none in this fixture -
    # every body is under the crush floor, which the byte-identical capture above proves).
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
