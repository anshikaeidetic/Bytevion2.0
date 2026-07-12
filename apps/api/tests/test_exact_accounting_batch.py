from __future__ import annotations

from uuid import uuid4

import byte_api.product as product
import pytest
from byte_api.app import create_app
from byte_api.byte_receipts import build_signed_receipt, verify_chain
from byte_api.byte_run_diff import aggregate_run_diff, diff_one_sample
from byte_api.db import SessionLocal
from byte_api.models import ByteRequest, Organization
from byte_api.schemas import ChatRequest
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> dict[str, str]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"batch-{suffix}@byte.test",
            "password": "Byte-password-123",
            "org_name": f"Batch {suffix}",
        },
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _model(
    client: TestClient,
    headers: dict[str, str],
    *,
    alias: str,
    endpoint_url: str,
) -> None:
    endpoint = client.post(
        "/api/v1/endpoints",
        headers=headers,
        json={
            "label": f"endpoint-{alias}",
            "endpoint_url": endpoint_url,
            "secret_key": f"secret-{uuid4().hex}",
            "adapter_profile": "byte_compatible",
        },
    )
    assert endpoint.status_code == 200, endpoint.text
    created = client.post(
        "/api/v1/aliases",
        headers=headers,
        json={
            "endpoint_id": endpoint.json()["id"],
            "alias": alias,
            "model_ref": f"provider-{alias}",
            "input_price_per_million": 1.0,
            "output_price_per_million": 2.0,
        },
    )
    assert created.status_code == 200, created.text


def test_batch_submit_runs_every_job_through_exact_runtime_and_preserves_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executions: list[tuple[ChatRequest, str, int | None]] = []

    async def fake_execute_chat(
        _session: object,
        request: ChatRequest,
        surface: str = "byte",
        org_id: int | None = None,
    ) -> tuple[str, dict[str, object]]:
        executions.append((request, surface, org_id))
        request_id = 700 + len(executions)
        return f"completed-{request_id}", {
            "request_id": request_id,
            "status": "ok",
            "error_code": "",
            "selected_alias": request.model,
        }

    monkeypatch.setattr(product, "execute_chat", fake_execute_chat)
    with TestClient(create_app()) as client:
        headers = _signup(client)
        first = f"batch-a-{uuid4().hex[:8]}"
        second = f"batch-b-{uuid4().hex[:8]}"
        tool = {
            "type": "function",
            "function": {
                "name": "shell",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                },
            },
        }
        for index in range(2):
            response = client.post(
                "/api/v1/batch/jobs",
                headers=headers,
                json={
                    "model": first,
                    "messages": [
                        {"role": "system", "content": "Keep the schema exact."},
                        {"role": "user", "content": f"task {index}"},
                    ],
                    "parameters": {
                        "temperature": 0,
                        "top_p": 0.7,
                        "max_tokens": 120,
                        "tools": [tool],
                        "tool_choice": "auto",
                        "parallel_tool_calls": True,
                        "response_format": {"type": "json_object"},
                        "seed": index,
                    },
                    "metadata": {"request_group": "first"},
                },
            )
            assert response.status_code == 200, response.text
        second_job = client.post(
            "/api/v1/batch/jobs",
            headers=headers,
            json={
                "model": second,
                "messages": [{"role": "user", "content": "other endpoint"}],
                "parameters": {"temperature": 0.3},
            },
        )
        assert second_job.status_code == 200, second_job.text

        submitted = client.post("/api/v1/batch/submit", headers=headers)
        assert submitted.status_code == 200, submitted.text
        body = submitted.json()
        assert body["submitted"] == 3
        assert body["completed"] == 3
        assert body["failed"] == 0
        assert body["prefix_groups"] == 2
        assert len(body["jobs"]) == 3
        assert "endpoint" not in submitted.text.lower()
        assert "provider" not in submitted.text.lower()
        assert len(executions) == 3
        assert all(surface == "byte_batch" for _, surface, _ in executions)
        assert {request.model for request, _, _ in executions} == {first, second}
        first_request = next(request for request, _, _ in executions if request.model == first)
        assert first_request.messages[0].content == "Keep the schema exact."
        assert first_request.temperature == 0
        assert first_request.top_p == 0.7
        assert first_request.max_tokens == 120
        assert first_request.tools == [tool]
        assert first_request.tool_choice == "auto"
        assert first_request.parallel_tool_calls is True
        assert first_request.response_format == {"type": "json_object"}
        assert first_request.metadata["batch_job_id"]
        assert first_request.metadata["slo_class"] == "batch"


def test_queued_batch_can_be_cancelled_without_provider_work() -> None:
    with TestClient(create_app()) as client:
        headers = _signup(client)
        alias = f"cancel-{uuid4().hex[:8]}"
        _model(client, headers, alias=alias, endpoint_url="https://cancel.test/v1")
        job = client.post(
            "/api/v1/batch/jobs",
            headers=headers,
            json={"model": alias, "messages": [{"role": "user", "content": "cancel"}]},
        ).json()["job"]
        cancelled = client.post(f"/api/v1/batch/jobs/{job['id']}/cancel", headers=headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["job"]["status"] == "cancelled"


def test_receipts_include_only_trusted_exact_measurements_and_preserve_signed_savings() -> None:
    async def scenario() -> None:
        async with SessionLocal() as session:
            suffix = uuid4().hex[:8]
            org = Organization(name=f"Receipt {suffix}", slug=f"receipt-{suffix}")
            session.add(org)
            await session.flush()
            trusted = [
                ByteRequest(
                    org_id=org.id,
                    status="ok",
                    endpoint_identity_match=True,
                    endpoint_identity=f"identity-{index}",
                    quality_result="passed",
                    measurement_basis="paired_measured",
                    usage_source="provider_reported",
                    opportunity_state="optimized",
                    method_ids_json='["byte_causal_context"]',
                    raw_cost_usd=1.0,
                    byte_cost_usd=byte_cost,
                    savings_usd=1.0 - byte_cost,
                    physical_input_tokens_removed=40,
                )
                for index, byte_cost in enumerate((0.7, 1.1))
            ]
            untrusted = ByteRequest(
                org_id=org.id,
                status="ok",
                endpoint_identity_match=True,
                quality_result="passed",
                measurement_basis="paired_measured",
                usage_source="usage_untrusted",
                raw_cost_usd=1.0,
                byte_cost_usd=0.1,
                savings_usd=0.9,
            )
            failed_quality = ByteRequest(
                org_id=org.id,
                status="ok",
                endpoint_identity_match=True,
                quality_result="failed",
                measurement_basis="paired_measured",
                usage_source="provider_reported",
                raw_cost_usd=1.0,
                byte_cost_usd=0.1,
                savings_usd=0.9,
            )
            session.add_all([*trusted, untrusted, failed_quality])
            await session.commit()
            receipt = await build_signed_receipt(
                session,
                org.id,
                signed_at="2026-07-11T00:00:00+00:00",
            )
            await session.commit()
            entries = receipt["entries"]
            assert [entry["request_id"] for entry in entries] == [row.id for row in trusted]
            assert [entry["savings_usd"] for entry in entries] == pytest.approx([0.3, -0.1])
            assert all(entry["measurement_basis"] == "paired_measured" for entry in entries)
            assert all(entry["quality_result"] == "passed" for entry in entries)
            assert all(entry["endpoint_identity_match"] is True for entry in entries)
            assert verify_chain(entries) == (True, -1, "ok")
            tampered = [dict(entry) for entry in entries]
            tampered[0]["savings_usd"] = 99.0
            assert verify_chain(tampered)[2] == "BYTE_RECEIPT_ENTRY_TAMPERED"
            assert receipt["checkpoint"]["payload"]["total_savings_usd"] == pytest.approx(0.2)

    with TestClient(create_app()) as client:
        assert client.portal is not None
        client.portal.call(scenario)


def test_same_model_run_diff_reports_signed_physical_deltas_without_model_routing() -> None:
    sample = diff_one_sample(
        recorded_turns=[
            {
                "content": "done",
                "tool_calls": [{"function": {"name": "shell"}}],
                "cost_usd": 1.0,
                "latency_ms": 500,
            }
        ],
        replayed_turns=[
            {
                "content": "done",
                "tool_calls": [{"function": {"name": "shell"}}],
                "cost_usd": 0.7,
                "latency_ms": 450,
            }
        ],
    )
    result = aggregate_run_diff(bundle_id="bundle-1", model="byte-model", samples=[sample])
    assert result["model"] == "byte-model"
    assert result["cost_delta_pct"] == -30.0
    assert result["latency_delta_pct"] == -10.0
    assert result["tool_sequence_divergence"] == 0
    assert result["output_similarity"] == 1.0
    assert "same-model exact-endpoint" in result["note"]
