"""Loop Sentinel — wiring proofs: trajectory reconstruction, loop detection, the advisory ladder."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient

FAILING_RESULT = "exit code 1\nFAILED tests/test_handler.py::test_total - assertion error in total()"


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"ls-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte LS {suffix}"},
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
    return client.post("/api/v1/keys", headers=headers, json={"name": "ls"}).json()["key"]


def _run_degenerate_loop(client: TestClient, key: str, alias: str, *, session_id: str, turns: int) -> None:
    """Drive N agent turns where the model re-runs the SAME failing command every time."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are the Byte coding agent."},
        {"role": "user", "content": "Make the failing handler test pass."},
    ]
    for index in range(turns):
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": messages, "metadata": {"byte_session": session_id}},
        )
        assert response.status_code == 200
        body = response.json()["choices"][0]["message"]
        tool_calls = body.get("tool_calls") or [
            {"id": f"c{index}", "type": "function", "function": {"name": "run_tests", "arguments": json.dumps({"k": "test_total"})}}
        ]
        messages = [
            *messages,
            {"role": "assistant", "content": body.get("content") or "", "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": str(tool_calls[0].get("id") or f"c{index}"), "content": FAILING_RESULT},
        ]


class _LoopingProvider:
    """Always re-emits the same failing tool call — the degenerate agent."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    async def __call__(self, payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        self.payloads.append(json.loads(json.dumps(payload, default=str)))
        return ByteNativeResult(
            content="",
            usage={"prompt_tokens": 200, "completion_tokens": 16},
            finish_reason="tool_calls",
            tool_calls=[{"id": f"c{len(self.payloads)}", "type": "function", "function": {"name": "run_tests", "arguments": json.dumps({"k": "test_total"})}}],
        )


def test_sentinel_detects_the_loop_and_injects_one_advisory(monkeypatch: Any) -> None:
    provider = _LoopingProvider()
    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_LOOP_SENTINEL_MODE", "active")
    monkeypatch.setenv("BYTE_LOOP_SENTINEL_CYCLE_THRESHOLD", "3")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ls-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            _run_degenerate_loop(client, key, alias, session_id=f"sess-{uuid4().hex[:6]}", turns=5)
            advisory_payloads = [
                p for p in provider.payloads
                if any("Byte loop notice" in str(m.get("content") or "") for m in p.get("messages", []) if isinstance(m, dict))
            ]
            assert advisory_payloads, "the stuck loop must receive an advisory"
            advisory_text_blob = "\n".join(
                str(m.get("content") or "") for m in advisory_payloads[0]["messages"] if isinstance(m, dict)
            )
            assert "run_tests" in advisory_text_blob, "the advisory must name the cycling tool"
            listing = client.get("/api/v1/requests", headers=headers).json()
            rows = listing if isinstance(listing, list) else listing.get("requests", [])
            traces = [client.get(f"/api/v1/requests/{row['id']}", headers=headers).json().get("decision_trace") or {} for row in rows[:2]]
            sentinel_traces = [t.get("loop_sentinel") or {} for t in traces]
            assert any((s.get("findings") or []) for s in sentinel_traces), "the cycle finding must be stamped"
            assert any(f.get("kind") == "tool_cycle" for s in sentinel_traces for f in s.get("findings") or [])
    finally:
        services.get_settings.cache_clear()


def test_sentinel_shadow_stamps_but_never_injects(monkeypatch: Any) -> None:
    provider = _LoopingProvider()
    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_LOOP_SENTINEL_MODE", "shadow")
    monkeypatch.setenv("BYTE_LOOP_SENTINEL_CYCLE_THRESHOLD", "3")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ls-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            _run_degenerate_loop(client, key, alias, session_id=f"sess-{uuid4().hex[:6]}", turns=5)
            assert not any(
                "Byte loop notice" in str(m.get("content") or "")
                for p in provider.payloads
                for m in p.get("messages", [])
                if isinstance(m, dict)
            ), "shadow mode must never inject"
            listing = client.get("/api/v1/requests", headers=headers).json()
            rows = listing if isinstance(listing, list) else listing.get("requests", [])
            trace = client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json().get("decision_trace") or {}
            sentinel = trace.get("loop_sentinel") or {}
            assert any(f.get("kind") == "tool_cycle" for f in sentinel.get("findings") or []), "shadow must still stamp the finding"
    finally:
        services.get_settings.cache_clear()


def test_sentinel_links_trajectory_without_session_id(monkeypatch: Any) -> None:
    """Prefix-linking: no session id, no harness changes — the transcript itself links the turns."""
    provider = _LoopingProvider()
    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_LOOP_SENTINEL_MODE", "active")
    monkeypatch.setenv("BYTE_LOOP_SENTINEL_CYCLE_THRESHOLD", "3")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers = _signup(client)
            alias = f"byte-ls-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": "You are the Byte coding agent."},
                {"role": "user", "content": f"Make the failing handler test pass for workspace {uuid4().hex[:6]}."},
            ]
            for index in range(5):
                response = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": alias, "messages": messages},
                )
                assert response.status_code == 200
                messages = [
                    *messages,
                    {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{index}", "type": "function", "function": {"name": "run_tests", "arguments": json.dumps({"k": "test_total"})}}]},
                    {"role": "tool", "tool_call_id": f"c{index}", "content": FAILING_RESULT},
                ]
            listing = client.get("/api/v1/requests", headers=headers).json()
            rows = listing if isinstance(listing, list) else listing.get("requests", [])
            trace = client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json().get("decision_trace") or {}
            sentinel = trace.get("loop_sentinel") or {}
            assert str(sentinel.get("trajectory_id") or "").startswith("link:"), "prefix linking must identify the trajectory"
            assert int(sentinel.get("turns") or 0) >= 3, "linked turns must accumulate"
            assert any(f.get("kind") == "tool_cycle" for f in sentinel.get("findings") or [])
    finally:
        services.get_settings.cache_clear()
