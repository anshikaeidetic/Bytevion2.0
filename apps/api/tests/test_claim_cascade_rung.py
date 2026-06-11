"""Claim-level cascade (Fix 6) — the third repair rung through the real execute path.

A deterministically failing claim (a wrong arithmetic equation the deterministic ladder refuses
to touch) escalates through ONE manifest-guided salvage call; the patch is kept only when the
answer then fully re-verifies. The rung consumes BYTE_CLAIM_LEVEL_CASCADE_ENABLED (dead before)
AND the org's claim_level_cascade toggle, books its spend on the extra-cost channel, and never
fires on streaming or when either key is off.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient

# A long draft (clears the salvage admission floor + EV gate at 3/15 prices) whose single failed
# claim is the wrong equation; everything else verifies. The deterministic ladder explicitly
# refuses arithmetic, so only the cascade rung can repair it.
BAD_EQUATION = "2 + 2 = 5"
DRAFT_ANSWER = (
    " ".join(
        f"The Byte ledger entry {index} records the signed cost delta of 0.5 and the channel split for the gateway request group."
        for index in range(20)
    )
    + f" The arithmetic check gives {BAD_EQUATION} for the final reconciliation of 12.5 units."
)
PATCH_RESPONSE = (
    "BYTE-SALVAGE: PATCH\n"
    "<<<<<<< FIND\n"
    f"{BAD_EQUATION}\n"
    "=======\n"
    "2 + 2 = 4\n"
    ">>>>>>> END\n"
)
# Long (>96 tokens, so the simple cache-first fast path does not strip the verifier layers) and
# structured ("table" -> the action router bids claim_level_cascade for this request).
PROMPT = (
    "Explain how the Byte ledger reconciles the signed cost deltas in the totals table and verify the arithmetic check."
    " The reconciliation context covers the ledger group entries recorded across every region and billing period in the"
    " workspace, including the signed totals, the channel splits, the per-request rows, the carry-over balances, the"
    " settlement windows, the adjustment notes, and the audit trail references kept for each ledger group under review this cycle."
)


class _CascadeProvider:
    """Generation calls return the failing draft; salvage-contract calls (the draft markers) return
    the scripted patch. Records every payload so lane pinning and call counts are assertable."""

    def __init__(self) -> None:
        self.generation_calls = 0
        self.salvage_calls = 0
        self.salvage_payloads: list[dict[str, Any]] = []

    async def __call__(self, payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        text = "\n".join(str(m.get("content") or "") for m in payload.get("messages", []) if isinstance(m, dict))
        if "BYTE-DRAFT-BEGIN" in text:
            self.salvage_calls += 1
            self.salvage_payloads.append(dict(payload))
            return ByteNativeResult(content=PATCH_RESPONSE, usage={"prompt_tokens": 700, "completion_tokens": 24}, finish_reason="stop")
        self.generation_calls += 1
        return ByteNativeResult(content=DRAFT_ANSWER, usage={"prompt_tokens": 40, "completion_tokens": 620}, finish_reason="stop")


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"cascade-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Cascade {suffix}"},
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


def _arm(monkeypatch: Any, *, cascade_env: str | None = "1") -> None:
    monkeypatch.setenv("BYTE_SALVAGE_MODE", "active")
    if cascade_env is None:
        monkeypatch.delenv("BYTE_CLAIM_LEVEL_CASCADE_ENABLED", raising=False)
    else:
        monkeypatch.setenv("BYTE_CLAIM_LEVEL_CASCADE_ENABLED", cascade_env)
    services.get_settings.cache_clear()


def _run(client: TestClient, key: str, alias: str, *, stream: bool = False) -> Any:
    body: dict[str, Any] = {"model": alias, "messages": [{"role": "user", "content": PROMPT}]}
    if stream:
        body["stream"] = True
    return client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)


def _setup(client: TestClient) -> tuple[dict[str, str], str, str]:
    headers = _signup(client)
    alias_name = f"byte-cascade-{uuid4().hex[:8]}"
    _create_alias(client, headers, alias_name)
    key = client.post("/api/v1/keys", headers=headers, json={"name": "cascade"}).json()["key"]
    # T3 (repair_not_retry's micro-patch) is disabled so the failure reaches the cascade rung;
    # deterministic_verifier stays armed via section_reuse/context_distill/output_bound.
    patched = client.patch("/api/v1/optimizations", headers=headers, json={"repair_not_retry": False})
    assert patched.status_code == 200
    assert patched.json()["settings"]["deterministic_verifier"] is True
    return headers, alias_name, key


def _latest_detail(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    listing = client.get("/api/v1/requests", headers=headers).json()
    rows = listing if isinstance(listing, list) else listing.get("requests", [])
    assert rows, "no recorded requests"
    return client.get(f"/api/v1/requests/{rows[0]['id']}", headers=headers).json()


def test_claim_cascade_patches_failed_claim_and_books_extra_cost(monkeypatch: Any) -> None:
    provider = _CascadeProvider()
    monkeypatch.setattr(services, "native_complete", provider)
    _arm(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, alias_name, key = _setup(client)
            response = _run(client, key, alias_name)
            assert response.status_code == 200
            content = response.json()["choices"][0]["message"]["content"]
            # Old code: the rung did not exist — the wrong equation shipped and the env was dead.
            assert "2 + 2 = 4" in content
            assert BAD_EQUATION not in content
            assert provider.generation_calls == 1
            assert provider.salvage_calls == 1, "exactly one cascade escalation call"
            # The failed-claim manifest rode the salvage instruction.
            salvage_text = "\n".join(str(m.get("content") or "") for m in provider.salvage_payloads[0].get("messages", []))
            assert "Regenerate only this missing or invalidated work" in salvage_text
            detail = _latest_detail(client, headers)
            assert detail["repair_status"] == "repaired_claim_cascade"
            assert detail["repair_attempts"] >= 1
            assert detail["verification_status"] == "verified"
            # The escalation call is booked on the extra-cost channel: billed cost exceeds the
            # generation call alone (40 in / 620 out at 3/15 per million).
            generation_only = (40 * 3.0 + 620 * 15.0) / 1_000_000
            assert detail["cost_usd"] > generation_only + 0.000_5
    finally:
        monkeypatch.delenv("BYTE_SALVAGE_MODE", raising=False)
        monkeypatch.delenv("BYTE_CLAIM_LEVEL_CASCADE_ENABLED", raising=False)
        services.get_settings.cache_clear()


def test_claim_cascade_respects_org_toggle_off(monkeypatch: Any) -> None:
    provider = _CascadeProvider()
    monkeypatch.setattr(services, "native_complete", provider)
    _arm(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, alias_name, key = _setup(client)
            assert client.patch("/api/v1/optimizations", headers=headers, json={"claim_level_cascade": False}).status_code == 200
            response = _run(client, key, alias_name)
            assert response.status_code == 200
            content = response.json()["choices"][0]["message"]["content"]
            assert BAD_EQUATION in content, "org opt-out: the rung never rewrites the answer"
            assert provider.salvage_calls == 0
            assert provider.generation_calls == 1
            detail = _latest_detail(client, headers)
            assert detail["repair_status"] != "repaired_claim_cascade"
            assert detail["verification_status"] == "failed"
    finally:
        monkeypatch.delenv("BYTE_SALVAGE_MODE", raising=False)
        monkeypatch.delenv("BYTE_CLAIM_LEVEL_CASCADE_ENABLED", raising=False)
        services.get_settings.cache_clear()


def test_claim_cascade_respects_env_kill_switch(monkeypatch: Any) -> None:
    provider = _CascadeProvider()
    monkeypatch.setattr(services, "native_complete", provider)
    _arm(monkeypatch, cascade_env=None)  # env unset -> default 0 -> operator has not armed it
    try:
        with TestClient(create_app()) as client:
            headers, alias_name, key = _setup(client)
            response = _run(client, key, alias_name)
            assert response.status_code == 200
            assert BAD_EQUATION in response.json()["choices"][0]["message"]["content"]
            assert provider.salvage_calls == 0
            detail = _latest_detail(client, headers)
            assert detail["repair_status"] != "repaired_claim_cascade"
    finally:
        monkeypatch.delenv("BYTE_SALVAGE_MODE", raising=False)
        services.get_settings.cache_clear()


def test_claim_cascade_never_fires_on_streaming(monkeypatch: Any) -> None:
    from byte_api.native_adapters import ByteNativeDelta

    salvage_calls = 0

    async def fail_if_called(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        nonlocal salvage_calls
        salvage_calls += 1
        return ByteNativeResult(content=PATCH_RESPONSE, usage={}, finish_reason="stop")

    def stream_gen() -> Any:
        async def _gen(payload: dict[str, Any], timeout_seconds: float) -> Any:
            yield ByteNativeDelta(delta=DRAFT_ANSWER)
            yield ByteNativeDelta(usage={"prompt_tokens": 40, "completion_tokens": 620}, finish_reason="stop", done=True)

        return _gen

    monkeypatch.setattr(services, "native_complete", fail_if_called)
    monkeypatch.setattr(services, "native_stream", stream_gen())
    _arm(monkeypatch)
    try:
        with TestClient(create_app()) as client:
            headers, alias_name, key = _setup(client)
            response = _run(client, key, alias_name, stream=True)
            assert response.status_code == 200
            assert BAD_EQUATION in response.text, "the streamed answer is already sent — no rewrite"
            assert salvage_calls == 0, "the cascade rung must never fire on a streamed answer"
            detail = _latest_detail(client, headers)
            assert detail["repair_status"] != "repaired_claim_cascade"
    finally:
        monkeypatch.delenv("BYTE_SALVAGE_MODE", raising=False)
        monkeypatch.delenv("BYTE_CLAIM_LEVEL_CASCADE_ENABLED", raising=False)
        services.get_settings.cache_clear()
