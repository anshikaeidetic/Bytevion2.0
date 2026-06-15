"""Gateway-Virtual Toolspace — wiring proofs through the real execute path.

A scripted agentic episode drives the live gateway: old tool results page out behind recall
stubs, the model's `byte_recall` call is served BY THE GATEWAY (no harness round trip), and an
over-budget catalog defers behind `byte_tool_search` with gateway-side promotion.
"""

from __future__ import annotations

import json
import re
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient

BIG_TOOL_RESULT = "\n".join(f"line {index}: ledger module section {index} reconciles channel {index % 7}" for index in range(240))
DEEP_LINE = "line 233: ledger module section 233 reconciles channel 2"


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"ts-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte TS {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={"label": f"endpoint-{alias_name}", "endpoint_url": f"https://provider-{alias_name}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
    )
    assert endpoint.status_code == 200
    alias = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={"endpoint_id": endpoint.json()["id"], "alias": alias_name, "model_ref": "private-model", "input_price_per_million": 3.0, "output_price_per_million": 15.0},
    )
    assert alias.status_code == 200


def _api_key(client: TestClient, headers: dict[str, str]) -> str:
    return client.post("/api/v1/keys", headers=headers, json={"name": "ts"}).json()["key"]


def _episode_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are the Byte ledger analyst."},
        {"role": "user", "content": "Audit the ledger module and report the reconciliation of section 233 in detail for the compliance file."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "read_module", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "h1", "content": BIG_TOOL_RESULT},
        {"role": "assistant", "content": "I have reviewed the module listing."},
        {"role": "user", "content": "Check the channel mapping table as well before writing anything."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "h2", "type": "function", "function": {"name": "read_mapping", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "h2", "content": "channel mapping verified: 7 channels active"},
        {"role": "assistant", "content": "The mapping is verified."},
        {"role": "user", "content": "Now write the detailed reconciliation note for section 233, quoting the module line verbatim so the compliance reviewers can verify it."},
    ]


def _activate(monkeypatch: Any) -> None:
    monkeypatch.setenv("BYTE_TOOLSPACE_MODE", "active")
    services.get_settings.cache_clear()


def test_toolspace_pages_and_serves_recall_without_harness_round_trip(monkeypatch: Any) -> None:
    provider_calls: list[dict[str, Any]] = []

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        # The gateway loop mutates the payload between hops; capture a snapshot, not a reference.
        provider_calls.append(json.loads(json.dumps(payload, default=str)))
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        if DEEP_LINE in text:
            return ByteNativeResult(content=f"Reconciliation note: {DEEP_LINE}", usage={"prompt_tokens": 900, "completion_tokens": 24}, finish_reason="stop")
        # Paging may be served by the virtual toolspace (hex handle) or the context engine
        # (ctx- handle); both store the original under ByteToolspacePage and the gateway serves
        # byte_recall for either. Accept whichever handle the active pager produced.
        match = re.search(r"\[byte-archived:([0-9a-zA-Z_-]+)\]", text)
        assert match, "the transcript must carry the paging stub"
        return ByteNativeResult(
            content="",
            usage={"prompt_tokens": 300, "completion_tokens": 16},
            finish_reason="tool_calls",
            tool_calls=[{"id": "v1", "type": "function", "function": {"name": "byte_recall", "arguments": json.dumps({"handle": match.group(1)})}}],
        )

    monkeypatch.setattr(services, "native_complete", provider)
    _activate(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ts-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": _episode_messages()},
            )
            assert response.status_code == 200
            content = response.json()["choices"][0]["message"]["content"]
            assert DEEP_LINE in content, "the recalled content must reach the final answer (lossless)"
            assert len(provider_calls) == 2, "one paged call + one gateway-served recall continuation"
            first_text = "\n".join(str(m.get("content") or "") for m in provider_calls[0]["messages"] if isinstance(m, dict))
            assert "[byte-archived:" in first_text and DEEP_LINE not in first_text, "the first call must carry the stub, not the content"
            assert any(
                isinstance(t, dict) and (t.get("function") or {}).get("name") == "byte_recall" for t in provider_calls[0].get("tools", [])
            ), "the recall tool must be injected"
            tool_msg = next(m for m in provider_calls[1]["messages"] if isinstance(m, dict) and str(m.get("role")) == "tool" and m.get("tool_call_id") == "v1")
            assert DEEP_LINE in str(tool_msg.get("content")), "the gateway must re-inflate the full content"
    finally:
        services.get_settings.cache_clear()


def test_toolspace_shadow_never_mutates_the_transcript(monkeypatch: Any) -> None:
    provider_calls: list[dict[str, Any]] = []

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        provider_calls.append(payload)
        return ByteNativeResult(content="plain answer", usage={"prompt_tokens": 900, "completion_tokens": 12}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_TOOLSPACE_MODE", "shadow")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ts-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": _episode_messages()},
            )
            assert response.status_code == 200
            text = "\n".join(str(m.get("content") or "") for m in provider_calls[0]["messages"] if isinstance(m, dict))
            assert "[byte-archived:" not in text, "shadow mode must not page"
            assert BIG_TOOL_RESULT.splitlines()[0] in text
            names = {str((t.get("function") or {}).get("name") or "") for t in provider_calls[0].get("tools", []) if isinstance(t, dict)}
            assert "byte_recall" not in names, "shadow mode must not inject virtual tools"
    finally:
        services.get_settings.cache_clear()


def test_toolspace_defers_oversized_catalog_and_promotes_on_search(monkeypatch: Any) -> None:
    big_catalog = [
        {
            "type": "function",
            "function": {
                "name": f"catalog_tool_{index}",
                "description": ("manages billing invoices for customers " if index == 41 else "performs workspace operation ") + "x" * 280,
                "parameters": {"type": "object", "properties": {"arg": {"type": "string", "description": "y" * 120}}},
            },
        }
        for index in range(48)
    ]
    provider_calls: list[dict[str, Any]] = []

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        provider_calls.append(json.loads(json.dumps(payload, default=str)))
        names = {str((t.get("function") or {}).get("name") or "") for t in payload.get("tools", []) if isinstance(t, dict)}
        if "catalog_tool_41" in names:
            return ByteNativeResult(
                content="",
                usage={"prompt_tokens": 500, "completion_tokens": 18},
                finish_reason="tool_calls",
                tool_calls=[{"id": "real1", "type": "function", "function": {"name": "catalog_tool_41", "arguments": "{}"}}],
            )
        return ByteNativeResult(
            content="",
            usage={"prompt_tokens": 420, "completion_tokens": 14},
            finish_reason="tool_calls",
            tool_calls=[{"id": "s1", "type": "function", "function": {"name": "byte_tool_search", "arguments": json.dumps({"query": "billing invoices"})}}],
        )

    monkeypatch.setattr(services, "native_complete", provider)
    _activate(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ts-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": "Create a billing invoice for the byte workspace customer account now."}],
                    "tools": big_catalog,
                    "tool_choice": "auto",
                },
            )
            assert response.status_code == 200
            first_names = [str((t.get("function") or {}).get("name") or "") for t in provider_calls[0].get("tools", []) if isinstance(t, dict)]
            assert "byte_tool_search" in first_names, "the deferred catalog must expose the search tool"
            assert len(first_names) < len(big_catalog), "the inline catalog must shrink"
            assert len(provider_calls) == 2, "the search hop must be served gateway-side"
            second_names = [str((t.get("function") or {}).get("name") or "") for t in provider_calls[1].get("tools", []) if isinstance(t, dict)]
            assert "catalog_tool_41" in second_names, "the matched tool must be promoted into the live catalog"
            body = response.json()["choices"][0]["message"]
            tool_calls = body.get("tool_calls") or []
            assert any((c.get("function") or {}).get("name") == "catalog_tool_41" for c in tool_calls), "the real tool call must reach the harness"
    finally:
        services.get_settings.cache_clear()
