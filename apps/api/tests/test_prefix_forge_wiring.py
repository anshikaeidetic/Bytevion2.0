"""Prefix Forge — wiring proofs through the real execute path."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from byte_prefix_forge import forge_observe_cached_tokens, reset_forge_observations
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"forge-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Forge {suffix}"},
    )
    assert response.status_code == 200
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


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
    return client.post("/api/v1/keys", headers=headers, json={"name": "forge"}).json()["key"]


SHUFFLED_TOOLS = [
    {"type": "function", "function": {"name": "zeta_tool", "description": "Z tool", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "alpha_tool", "description": "A tool", "parameters": {"type": "object", "properties": {"y": {"type": "string"}, "x": {"type": "string"}}}}},
]


def test_forge_canonicalizes_tools_in_active_mode(monkeypatch: Any) -> None:
    seen_payloads: list[dict[str, Any]] = []

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        seen_payloads.append(payload)
        return ByteNativeResult(content="ok byte answer", usage={"prompt_tokens": 30, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_PREFIX_FORGE_MODE", "active")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _auth = _signup(client)
            alias = f"byte-forge-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": "Use whichever tool applies to summarize the Byte ledger."}], "tools": SHUFFLED_TOOLS},
            )
            assert response.status_code == 200
            payload = seen_payloads[-1]
            names = [t["function"]["name"] for t in payload.get("tools", []) if isinstance(t, dict) and isinstance(t.get("function"), dict)]
            assert names == sorted(names), f"tools must be canonically ordered, got {names}"
            metadata = payload.get("metadata") or {}
            assert metadata.get("byte_prefix_affinity"), "active forge must stamp the affinity key"
    finally:
        services.get_settings.cache_clear()


def test_forge_shadow_measures_without_mutating(monkeypatch: Any) -> None:
    seen_payloads: list[dict[str, Any]] = []

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        seen_payloads.append(payload)
        return ByteNativeResult(content="ok byte answer", usage={"prompt_tokens": 30, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_PREFIX_FORGE_MODE", "shadow")
    services.get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, _auth = _signup(client)
            alias = f"byte-forge-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            key = _api_key(client, headers)
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": alias, "messages": [{"role": "user", "content": "Use whichever tool applies to summarize the Byte ledger."}], "tools": SHUFFLED_TOOLS},
            )
            assert response.status_code == 200
            payload = seen_payloads[-1]
            names = [t["function"]["name"] for t in payload.get("tools", []) if isinstance(t, dict) and isinstance(t.get("function"), dict)]
            assert names == ["zeta_tool", "alpha_tool"], "shadow mode must not reorder the catalog"
            assert not (payload.get("metadata") or {}).get("byte_prefix_affinity"), "shadow must not stamp the payload"
    finally:
        services.get_settings.cache_clear()


def test_forge_holds_session_compaction_on_cache_warm_scope(monkeypatch: Any) -> None:
    """The cache-coherence cost model: a long transcript that would normally be compacted is left
    byte-stable when the measured provider cache discount outweighs the compaction savings."""

    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        return ByteNativeResult(content="ok byte answer", usage={"prompt_tokens": 2000, "completion_tokens": 8}, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    monkeypatch.setenv("BYTE_PREFIX_FORGE_MODE", "active")
    services.get_settings.cache_clear()
    reset_forge_observations()
    try:
        with TestClient(create_app()) as client:
            headers, _auth = _signup(client)
            alias = f"byte-forge-{uuid4().hex[:8]}"
            _create_alias(client, headers, alias)
            # Adaptive calibration may disable quiet layers between requests; this test isolates
            # the forge gate, so pin the layer set stable.
            assert client.patch("/api/v1/optimizations", headers=headers, json={"adaptive_calibration": False}).status_code == 200
            key = _api_key(client, headers)
            turns = []
            for index in range(7):
                # Embed a durable constraint (must/always) AND facts (version=, path=) in the older turns
                # so the transcript genuinely COMPACTS (status "compacted"); the realized-savings cache
                # gate then has a real compaction to hold on the warm scope (filler-only turns never
                # compact, so the old predictive gate's pre-emptive hold was masking that).
                turns.append({"role": "user", "content": f"Question {index}: you must always reconcile ledger area {index}; the ledger endpoint version=3 lives at path=/srv/ledger/{index}.key. " + "ledger context detail " * 40})
                turns.append({"role": "assistant", "content": f"Answer {index}: " + "ledger answer detail " * 40})
            turns.append(
                {
                    "role": "user",
                    "content": "Final question: summarize the whole ledger discussion now. "
                    + " ".join(f"Cover the treatment of ledger area {index} including its measured channel reconciliation evidence." for index in range(10)),
                }
            )

            captured: dict[str, Any] = {}
            original_record = services._record_chat_metrics

            async def spy_record(*args: Any, **kwargs: Any) -> dict[str, Any]:
                captured["session_memory"] = dict((kwargs.get("optimizations") or {}).get("session_memory_metrics") or {})
                return await original_record(*args, **kwargs)

            monkeypatch.setattr(services, "_record_chat_metrics", spy_record)

            # Cold scope: compaction is allowed exactly as before the forge.
            first = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": turns})
            assert first.status_code == 200
            cold_status = str(captured.get("session_memory", {}).get("status") or "")
            assert cold_status != "held_cache_coherence"

            # Warm scope: the org's traffic measurably hits the provider cache; compaction held.
            org_scope = f"{int(_auth['org']['id'])}:{alias}"
            forge_observe_cached_tokens(org_scope, 100000)
            forge_observe_cached_tokens(org_scope, 100000)
            forge_observe_cached_tokens(org_scope, 100000)

            second = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json={"model": alias, "messages": turns})
            assert second.status_code == 200
            warm_status = str(captured.get("session_memory", {}).get("status") or "")
            assert warm_status == "held_cache_coherence", f"expected hold on warm scope, got {warm_status}"
    finally:
        reset_forge_observations()
        services.get_settings.cache_clear()
