"""Destroyed context is telemetry (context_trimmed_tokens), never an ATTRIBUTED saving.

Session-memory compaction and window trims DELETE transcript content. The old math
quoted the would-have-paid baseline at the pre-deletion size, booking the destroyed
region as savings. Now the deleted tokens ride context_trimmed_tokens/_source and the
would-have-paid basis excludes them, so no attributed channel (compression/single-model/
routing/cache) credits a destructive trim; only the unattributed reconciliation bucket
carries the estimator residual on the retained payload. An honestly engaged compressor
still credits, and reversible recall-backed compaction is compression (covered elsewhere).
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import byte_api.services as services
from byte_api.app import create_app
from byte_api.db import SessionLocal, engine
from byte_api.models import ByteRequest
from byte_api.native_adapters import ByteNativeResult
from fastapi.testclient import TestClient
from sqlalchemy import select


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:8]
    response = client.post(
        "/api/v1/auth/signup",
        json={"email": f"trim-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Trim {suffix}"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _create_alias(client: TestClient, headers: dict[str, str], alias_name: str, model_ref: str = "private-model") -> None:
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


def _fake_provider(monkeypatch: Any) -> None:
    async def complete(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        return ByteNativeResult(
            content="Measured stable answer for the trim telemetry proof.",
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": 9},
            finish_reason="stop",
        )

    monkeypatch.setattr(services, "native_complete", complete)


def _fetch_row(alias: str) -> ByteRequest:
    async def _row() -> ByteRequest:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id.desc()))
            return next(iter(result.scalars()))

    return asyncio.run(_row())


def test_session_compaction_books_zero_savings(monkeypatch: Any) -> None:
    _fake_provider(monkeypatch)
    alias = f"byte-trim-sm-{uuid4().hex[:8]}"
    fact_turn = (
        "Always deploy to eu-west-1 and keep eu-central-1 as the failover region. "
        "Use port 8443 for the invoice service behind the byte-edge proxy. "
        "You must route customer escalations to the dispute queue within four hours. "
        "Never shorten the 400-day audit retention window on the enterprise plan. "
    ) * 8
    messages: list[dict[str, str]] = []
    for index in range(6):
        messages.append({"role": "user", "content": f"Context block {index}: {fact_turn}"})
        messages.append({"role": "assistant", "content": f"Acknowledged block {index}; constraints recorded for the rollout plan."})
    # The live ask stays above the simple-cache-first threshold (~96 tokens) so the
    # transcript-touching layers run exactly as they would for a real working session.
    messages.append(
        {
            "role": "user",
            "content": (
                "Summarize the deployment constraints recorded across every context block above, "
                "covering the primary and failover regions, the invoice service port and proxy, "
                "the dispute queue routing window, the audit retention policy, and call out any "
                "constraint that conflicts between blocks. Present the summary as two tight lines "
                "followed by a one-line risk note for the rollout review meeting tomorrow morning. "
                "Do not invent constraints that were never stated in the blocks; cite the block index "
                "for each constraint you keep so the reviewer can trace it back to its source quickly."
            ),
        }
    )
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        # Compression family off: what remains is PURE compaction (deletion), which must
        # book exactly zero savings.
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"compression": False, "context_distill": False, "prompt_module": False})
        assert patched.status_code == 200, patched.text
        key = client.post("/api/v1/keys", headers=headers, json={"name": "trim"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": messages},
        )
        assert response.status_code == 200, response.text
        dashboard = client.get("/api/v1/dashboard/summary", headers=headers).json()

    row = _fetch_row(alias)
    assert str(row.session_memory_status or "") == "compacted", row.session_memory_status
    assert int(row.context_trimmed_tokens or 0) > 0
    assert str(row.context_trim_source or "") == "session_memory"
    # Destructive (non-recall-backed) compaction: the deleted region is excluded from the
    # would-have-paid basis, so NO attributed channel books a saving — compression and the
    # single-model figure are both zero. Any estimator residual (chars/4 basis vs the
    # provider's confirmed count on the RETAINED payload, under a non-pass guard) is confined
    # to the unattributed reconciliation bucket and is never a claimed saving.
    assert float(row.compression_savings_usd) == 0.0
    assert float(row.single_model_savings_usd or 0.0) == 0.0
    assert float(row.routing_savings_usd or 0.0) == 0.0
    assert float(row.savings_usd) == float(row.unattributed_savings_usd or 0.0)
    assert abs(float(row.byte_cost_usd) + float(row.savings_usd) - float(row.raw_cost_usd)) < 1e-9
    assert int(dashboard["context_trimmed_tokens"]) == int(row.context_trimmed_tokens or 0)


def test_window_trim_is_telemetry_not_savings(monkeypatch: Any) -> None:
    _fake_provider(monkeypatch)
    alias = f"byte-trim-win-{uuid4().hex[:8]}"
    # 7 body messages (session memory needs more), each ~6K tokens against a 16K-window
    # model: the window budget must trim and record what it deleted. Compression is
    # PATCHed off so the overflow reaches the window check undisturbed.
    def _block(section: int) -> str:
        return "\n".join(
            f"Section {section} entry {line}: incident {uuid4().hex[:6]} resolved by rotating the {line}-th credential and revalidating the mesh."
            for line in range(260)
        )

    messages: list[dict[str, str]] = []
    for index in range(3):
        messages.append({"role": "user", "content": f"Section {index}: {_block(index)}"})
        messages.append({"role": "assistant", "content": f"Section {index} archived."})
    messages.append({"role": "user", "content": "Answer from the most recent section only: what is archived?"})
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias, model_ref="gpt-3.5-turbo")
        patched = client.patch("/api/v1/optimizations", headers=headers, json={"compression": False, "context_distill": False, "prompt_module": False})
        assert patched.status_code == 200, patched.text
        key = client.post("/api/v1/keys", headers=headers, json={"name": "trim"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": messages},
        )
        assert response.status_code == 200, response.text

    row = _fetch_row(alias)
    assert int(row.context_trimmed_tokens or 0) > 0
    assert str(row.context_trim_source or "") in {"window_budget", "multiple"}
    # Window trim is pure deletion: no attributed channel may book it. The estimator residual
    # on the RETAINED payload lands in the unattributed bucket, never a claimed saving.
    assert float(row.compression_savings_usd) == 0.0
    assert float(row.single_model_savings_usd or 0.0) == 0.0
    assert float(row.routing_savings_usd or 0.0) == 0.0
    assert float(row.savings_usd) == float(row.unattributed_savings_usd or 0.0)
    assert abs(float(row.byte_cost_usd) + float(row.savings_usd) - float(row.raw_cost_usd)) < 1e-9


def test_engaged_compressor_still_credits(monkeypatch: Any) -> None:
    _fake_provider(monkeypatch)
    alias = f"byte-trim-comp-{uuid4().hex[:8]}"
    filler = "\n".join(
        f"Reference note {index}: this background paragraph repeats boilerplate context that adds no task signal {index}."
        for index in range(40)
    )
    messages = [
        {"role": "user", "content": filler},
        {"role": "assistant", "content": "Context noted for the dispute review."},
        {"role": "user", "content": "Question: list the two Byte invoice dispute steps."},
    ]
    with TestClient(create_app()) as client:
        headers = _signup(client)
        _create_alias(client, headers, alias)
        key = client.post("/api/v1/keys", headers=headers, json={"name": "trim"}).json()["key"]
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": alias, "messages": messages},
        )
        assert response.status_code == 200, response.text

    row = _fetch_row(alias)
    assert str(row.compression_status or "") in {"compressed", "byte_fallback", "context_distill"}
    assert float(row.compression_savings_usd) > 0.0, "guard-passed engaged compression lost its credit"
    assert str(row.quality_guard_state or "") in {"quality_held", "quality_improved", "passed_verification"}
    assert int(row.context_trimmed_tokens or 0) == 0
    assert abs(float(row.byte_cost_usd) + float(row.savings_usd) - float(row.raw_cost_usd)) < 1e-9
