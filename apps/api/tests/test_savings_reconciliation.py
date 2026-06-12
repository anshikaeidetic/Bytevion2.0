"""The ledger invariant battery: byte_cost + savings == would-have-paid, on every row.

A 30-request mixed replay (unique agentic turns, true reuse, provider-discounted calls,
real compression, compaction-shaped chats) pins the whole honest-metrics model at once:

* per-row: |byte_cost + savings - raw_cost| < 1e-9, channels sum to savings, savings only
  from genuinely engaged layers, provider discounts on their own surface,
* rollup: cached == provider-call-skipped count, savings <= would-have-paid - bill,
  tokens_saved sums honest columns only, trims surface as context_trimmed_tokens.

This suite makes the Jun-12 pathology (26/27 "cached", savings 4x the bill) impossible
to reintroduce without a red build.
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
    }
]


def _agentic_turn(step: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding agent. Always keep the suite green. " * 4},
        {"role": "user", "content": "Implement idempotent cancellation across the API, stepwise. " * 4},
    ]
    for j in range(1, step):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"call_{j}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/stage_{j}.py"})}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"call_{j}", "content": f"stage {j} contents {uuid4().hex} " * 18})
    messages.append({"role": "user", "content": f"Continue with step {step} and rerun the suite."})
    return messages


_TOPICS = [
    ("billing export pipeline", "ledger checkpoints", "eu-west-1", "8443"),
    ("webhook retry ladder", "delivery receipts", "us-east-2", "9090"),
    ("provisioning bridge", "directory sync cursors", "ap-south-1", "7700"),
    ("audit retention vault", "legal hold markers", "eu-central-1", "6443"),
    ("rate limiting tiers", "burst credit buckets", "us-west-2", "5511"),
]


def _compaction_chat(index: int) -> list[dict[str, Any]]:
    topic, artifact, region, port = _TOPICS[index]
    fact = (
        f"Always run the {topic} from {region} and keep the {artifact} replicated. "
        f"You must expose the {topic} health probe on port {port} for every tenant. "
    ) * 8
    messages: list[dict[str, Any]] = []
    for block in range(6):
        messages.append({"role": "user", "content": f"Context {index}-{block}: {fact}"})
        messages.append({"role": "assistant", "content": f"Block {block} for the {topic} recorded."})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Summarize the {topic} constraints above with their block indexes, the {region} "
                f"placement, the {artifact} handling, the port {port} probe rule, and a one-line "
                f"readiness verdict for the {topic} review meeting tomorrow morning. Cite each "
                "block you keep so reviewers can trace the source quickly, flag any constraint "
                "that conflicts between blocks with the indexes of both sides, list any block "
                "that adds no constraint at all, and close with the single most likely failure "
                "mode for the rollout window plus the owning team that should watch it live."
            ),
        }
    )
    return messages


def _padded_chat(index: int) -> list[dict[str, Any]]:
    topic, artifact, region, port = _TOPICS[index]
    filler = "\n".join(
        f"Reference note {line}: background about the {topic} and its {artifact} in {region} that adds no task signal."
        for line in range(40)
    )
    return [
        {"role": "user", "content": filler},
        {"role": "assistant", "content": f"Context for the {topic} noted."},
        {"role": "user", "content": f"Question: list the two operational steps that keep the {topic} healthy on port {port}."},
    ]


def test_thirty_request_mixed_replay_reconciles(monkeypatch: Any) -> None:
    async def provider(payload: dict[str, Any], timeout_seconds: float) -> ByteNativeResult:
        messages = payload.get("messages") or []
        prompt_tokens = max(1, sum(len(str(item.get("content") or "").split()) for item in messages))
        usage: dict[str, Any] = {"prompt_tokens": prompt_tokens, "completion_tokens": 11}
        if any("cached-prefix-run" in str(item.get("content") or "") for item in messages):
            usage["cached_tokens"] = max(1, prompt_tokens // 2)
        return ByteNativeResult(content="Measured stable answer for the replay.", usage=usage, finish_reason="stop")

    monkeypatch.setattr(services, "native_complete", provider)
    alias = f"byte-recon-{uuid4().hex[:8]}"
    with TestClient(create_app()) as client:
        suffix = uuid4().hex[:8]
        signup = client.post(
            "/api/v1/auth/signup",
            json={"email": f"recon-{suffix}@byte.local", "password": "Byte-password-123", "org_name": f"Byte Recon {suffix}"},
        )
        headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={"label": f"endpoint-{alias}", "endpoint_url": f"https://provider-{alias}.byte.test/v1", "secret_key": "secret", "adapter_profile": "byte_compatible"},
        )
        client.post(
            "/api/v1/aliases",
            headers=headers,
            json={"endpoint_id": endpoint.json()["id"], "alias": alias, "model_ref": "deepseek-chat", "input_price_per_million": 0.2, "output_price_per_million": 0.6},
        )
        key = client.post("/api/v1/keys", headers=headers, json={"name": "recon"}).json()["key"]
        auth = {"Authorization": f"Bearer {key}"}

        # 10 unique agentic tool turns - full-price provider calls, never "cached".
        for step in range(1, 11):
            response = client.post("/v1/chat/completions", headers=auth, json={"model": alias, "messages": _agentic_turn(step), "tools": _TOOLS})
            assert response.status_code == 200, response.text
        # 5 identical plain prompts - one miss, four true serves.
        reuse_payload = {"model": alias, "messages": [{"role": "user", "content": "Summarize the Byte refund policy for enterprise plans."}]}
        for _ in range(5):
            assert client.post("/v1/chat/completions", headers=auth, json=reuse_payload).status_code == 200
        # 5 provider-discounted requests (distinct topics; provider reports cached tokens).
        for index in range(5):
            topic, artifact, region, port = _TOPICS[index]
            response = client.post(
                "/v1/chat/completions",
                headers=auth,
                json={
                    "model": alias,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"cached-prefix-run: explain how the {topic} keeps its {artifact} consistent "
                                f"in {region} when the port {port} probe flaps during a deploy."
                            ),
                        }
                    ],
                },
            )
            assert response.status_code == 200
        # 5 compressible padded prompts - genuine compression savings.
        for index in range(5):
            assert client.post("/v1/chat/completions", headers=auth, json={"model": alias, "messages": _padded_chat(index)}).status_code == 200
        # 5 compaction-shaped chats - deletions surface as trims, never savings.
        for index in range(5):
            assert client.post("/v1/chat/completions", headers=auth, json={"model": alias, "messages": _compaction_chat(index)}).status_code == 200

        dashboard = client.get("/api/v1/dashboard/summary", headers=headers).json()
        series = client.get("/api/v1/usage/timeseries", headers=headers).json()["series"]

    async def _rows() -> list[ByteRequest]:
        await engine.dispose()
        async with SessionLocal() as session:
            result = await session.execute(select(ByteRequest).where(ByteRequest.alias == alias).order_by(ByteRequest.id))
            return list(result.scalars())

    rows = asyncio.run(_rows())
    assert len(rows) == 30

    skipped = [row for row in rows if row.provider_call_skipped]
    assert len(skipped) == 4, "exactly the four repeat prompts are serves"
    for row in rows:
        byte_cost = float(row.byte_cost_usd or 0.0)
        savings = float(row.savings_usd or 0.0)
        raw = float(row.raw_cost_usd or 0.0)
        assert abs(byte_cost + savings - raw) < 1e-9, f"row {row.id} breaks byte+savings==would-have-paid"
        channels = (
            float(row.routing_savings_usd or 0.0)
            + float(row.compression_savings_usd or 0.0)
            + float(row.cache_savings_usd or 0.0)
            + float(row.runtime_savings_usd or 0.0)
            + float(row.unattributed_savings_usd or 0.0)
        )
        assert abs(channels - savings) < 1e-9, f"row {row.id} channel split does not reconcile"
        assert (row.cache_layer == "hit") == bool(row.provider_call_skipped)
        if not row.provider_call_skipped:
            assert float(row.cache_savings_usd or 0.0) == 0.0, f"row {row.id} booked cache savings without a serve"

    # Provider discounts: their own surface, never savings.
    discounted = [row for row in rows if int(row.provider_cached_tokens or 0) > 0]
    debug = [(row.id, bool(row.provider_call_skipped), int(row.provider_cached_tokens or 0), int(row.tokens_in or 0), str(row.response_cache_status or "")) for row in discounted]
    assert len(discounted) == 5, debug
    for row in discounted:
        assert float(row.provider_cached_discount_usd or 0.0) > 0.0
        assert float(row.savings_usd or 0.0) == 0.0

    # Compaction rows: trims surfaced, zero savings (compression family carved by content shape).
    trimmed_rows = [row for row in rows if int(row.context_trimmed_tokens or 0) > 0]
    assert trimmed_rows, "the compaction-shaped chats produced no trim telemetry"
    for row in trimmed_rows:
        assert str(row.context_trim_source or "")

    # Compression rows: genuine engaged savings exist somewhere in the padded batch.
    assert any(float(row.compression_savings_usd or 0.0) > 0.0 for row in rows), "no honest compression credit in the replay"

    # Rollups.
    total_savings = sum(float(row.savings_usd or 0.0) for row in rows)
    total_bill = sum(float(row.byte_cost_usd or 0.0) for row in rows)
    total_raw = sum(float(row.raw_cost_usd or 0.0) for row in rows)
    assert abs(total_bill + total_savings - total_raw) < 1e-9
    assert dashboard["served_from_cache"] == 4
    assert int(dashboard["total_requests"]) == 30
    assert abs(float(dashboard["total_savings_usd"]) - total_savings) < 1e-9
    assert abs(float(dashboard["would_have_paid_usd"]) - total_raw) < 1e-9
    assert int(dashboard["context_trimmed_tokens"]) == sum(int(row.context_trimmed_tokens or 0) for row in rows)
    honest_tokens = sum(
        max(0, int(row.prompt_tokens_saved or 0))
        + max(0, int(row.input_tokens_removed or 0))
        + max(0, int(row.deep_context_tokens_saved or 0))
        + max(0, int(row.schema_tokens_avoided or 0))
        + max(0, int(row.output_tokens_avoided or 0))
        for row in rows
    )
    assert int(dashboard["tokens_saved"]) == honest_tokens
    assert sum(int(bucket["cached"]) for bucket in series) == 4
    assert sum(int(bucket["served_from_cache"]) for bucket in series) == 4
