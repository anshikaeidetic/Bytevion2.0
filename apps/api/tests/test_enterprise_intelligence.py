from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from byte_api import enterprise_connectors
from byte_api.app import create_app
from byte_api.auth import access_token_for
from byte_api.byte_recorder import recorder_enabled_for_org
from byte_api.config import get_settings
from byte_api.db import SessionLocal
from byte_api.enterprise_connectors import (
    _anthropic_events,
    _aws_events,
    _cloud_http_events,
    _openai_events,
    invoice_cost_events,
    normalize_import_records,
    parse_cost_csv,
    parse_invoice_csv,
    sync_connector,
    validate_connector_url,
)
from byte_api.enterprise_connectors import (
    test_connector as probe_connector,
)
from byte_api.models import (
    ByteAiSeat,
    ByteAiSubscription,
    ByteContextNode,
    ByteContextSession,
    ByteExternalAccount,
    ByteExternalCostEvent,
    ByteExternalInvoice,
    ByteRequest,
    ByteRunBundle,
    ByteRunTurn,
    ByteUser,
    Organization,
)
from fastapi.testclient import TestClient
from sqlalchemy import select, text


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"enterprise-{suffix}@byte.local",
            "password": "Byte-password-123",
            "org_name": f"Byte Enterprise {suffix}",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


async def _raw_secret(account_id: str) -> str:
    async with SessionLocal() as session:
        return str(
            (
                await session.execute(
                    text(
                        "SELECT secret_config FROM byte_external_accounts WHERE id = :id"
                    ),
                    {"id": account_id},
                )
            ).scalar_one()
        )


async def _set_enterprise_plan(org_id: int) -> None:
    async with SessionLocal() as session:
        organization = await session.get(Organization, org_id)
        assert organization is not None
        organization.plan = "enterprise"
        await session.commit()


def test_enterprise_keys_require_valid_team_attribution() -> None:
    with TestClient(create_app()) as client:
        headers, owner = _signup(client)
        org_id = int(owner["org"]["id"])
        asyncio.run(_set_enterprise_plan(org_id))
        principals = client.get("/api/v1/principals", headers=headers)
        assert principals.status_code == 200, principals.text
        principal_id = principals.json()["principals"][0]["id"]

        invalid_team = client.post(
            "/api/v1/teams",
            headers=headers,
            json={"name": "Invalid", "manager_principal_id": str(uuid4())},
        )
        assert invalid_team.status_code == 400
        assert invalid_team.json()["detail"] == "BYTE_TEAM_MANAGER_INVALID"
        team = client.post(
            "/api/v1/teams",
            headers=headers,
            json={"name": "Engineering", "manager_principal_id": principal_id},
        )
        assert team.status_code == 200, team.text

        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={
                "label": "Enterprise provider",
                "endpoint_url": "https://provider.test/v1",
                "secret_key": "test-secret",
                "adapter_profile": "byte_compatible",
            },
        )
        assert endpoint.status_code == 200, endpoint.text
        alias = client.post(
            "/api/v1/aliases",
            headers=headers,
            json={
                "endpoint_id": endpoint.json()["id"],
                "alias": "enterprise-model",
                "model_ref": "provider-model",
            },
        )
        assert alias.status_code == 200, alias.text
        key_payload = {
            "name": "Enterprise coding",
            "harness": "cline",
            "model_alias": "enterprise-model",
            "principal_id": principal_id,
        }
        missing_team = client.post("/api/v1/keys", headers=headers, json=key_payload)
        assert missing_team.status_code == 400
        assert missing_team.json()["detail"] == "BYTE_ENTERPRISE_KEY_TEAM_REQUIRED"
        created = client.post(
            "/api/v1/keys",
            headers=headers,
            json={**key_payload, "team_id": team.json()["id"]},
        )
        assert created.status_code == 200, created.text
        assert created.json()["record"]["team_id"] == team.json()["id"]


def test_connector_secret_is_encrypted_write_only_and_redacted() -> None:
    with TestClient(create_app()) as client:
        headers, _owner = _signup(client)
        secret = f"admin-{uuid4().hex}"
        created = client.post(
            "/api/v1/connectors",
            headers=headers,
            json={
                "provider": "openai",
                "name": "OpenAI finance",
                "secret": {"admin_key": secret},
                "scopes": ["organization.costs.read"],
            },
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["has_secret"] is True
        assert secret not in created.text
        listed = client.get("/api/v1/connectors", headers=headers)
        assert listed.status_code == 200
        assert secret not in listed.text
        assert secret not in asyncio.run(_raw_secret(body["id"]))
        rejected_scope = client.post(
            "/api/v1/connectors",
            headers=headers,
            json={
                "provider": "openai",
                "name": "Write scope",
                "scopes": ["organization.write"],
            },
        )
        assert rejected_scope.status_code == 400
        assert rejected_scope.json()["detail"] == "BYTE_CONNECTOR_SCOPE_NOT_ALLOWED"


def test_connector_url_rejects_private_and_unlisted_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        enterprise_connectors.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )
    with pytest.raises(ValueError, match="BYTE_CONNECTOR_HOST_UNREACHABLE"):
        asyncio.run(validate_connector_url("openai", "https://api.openai.com/v1"))
    with pytest.raises(ValueError, match="BYTE_CONNECTOR_HOST_NOT_ALLOWED"):
        asyncio.run(validate_connector_url("openai", "https://metadata.example/v1"))
    with pytest.raises(ValueError, match="BYTE_CONNECTOR_URL_INVALID"):
        asyncio.run(validate_connector_url("openai", "http://api.openai.com/v1"))


def test_supported_provider_connectors_normalize_pagination_cloud_and_aws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_request(
        method: str,
        url: str,
        *,
        provider: str,
        **kwargs: Any,
    ) -> Any:
        calls.append((provider, method))
        params = kwargs.get("params") or {}
        if provider == "openai":
            return {
                "data": [
                    {
                        "start_time": 1_784_064_000,
                        "results": [
                            {
                                "amount": {"value": 1.25, "currency": "usd"},
                                "line_item": "responses",
                                "api_key_id": "key-a",
                            }
                        ],
                    }
                ],
                "has_more": "page" not in params,
                "next_page": "next" if "page" not in params else "",
            }
        if provider == "anthropic":
            return {
                "data": [
                    {
                        "starting_at": "2026-07-01T00:00:00Z",
                        "results": [
                            {
                                "amount": {"value": 250},
                                "description": "messages",
                                "workspace_id": "workspace-a",
                            }
                        ],
                    }
                ],
                "has_more": False,
            }
        return {
            "rows": [
                {
                    "id": f"{provider}-1",
                    "service": "AI",
                    "cost": "3.5",
                    "currency": "USD",
                    "date": "2026-07-01T00:00:00Z",
                }
            ]
        }

    async def allow_url(provider: str, url: str) -> str:
        _ = provider
        return url

    monkeypatch.setattr(enterprise_connectors, "_request_json", fake_request)
    monkeypatch.setattr(enterprise_connectors, "validate_connector_url", allow_url)
    now = datetime(2026, 7, 12, tzinfo=UTC)
    start = now - timedelta(days=30)

    def account(
        provider: str,
        *,
        secret: dict[str, str],
        config: dict[str, Any] | None = None,
    ) -> ByteExternalAccount:
        return ByteExternalAccount(
            id=str(uuid4()),
            org_id=1,
            provider=provider,
            name=provider,
            secret_config=json.dumps(secret),
            config_json=json.dumps(config or {}),
        )

    async def scenario() -> None:
        openai_events, cursor = await _openai_events(
            account("openai", secret={"admin_key": "secret"}), start, now
        )
        assert len(openai_events) == 2
        assert cursor == ""
        assert openai_events[0].normalized_amount_usd == 1.25
        anthropic_events, _ = await _anthropic_events(
            account("anthropic", secret={"admin_key": "secret"}), start, now
        )
        assert anthropic_events[0].normalized_amount_usd == 2.5
        for provider, endpoint in (
            ("google_cloud", "https://bigquery.googleapis.com/query"),
            ("azure", "https://management.azure.com/query"),
        ):
            events, _ = await _cloud_http_events(
                account(
                    provider,
                    secret={"access_token": "secret"},
                    config={"query_url": endpoint, "query": {"scope": "daily"}},
                ),
                start,
                now,
            )
            assert events[0].normalized_amount_usd == 3.5
            assert (await probe_connector(
                account(
                    provider,
                    secret={"access_token": "secret"},
                    config={"query_url": endpoint},
                )
            ))["status"] == "connected"

        csv_body = (
            b"identity/LineItemId,lineItem/UsageStartDate,product/ProductName,"
            b"lineItem/ProductCode,lineItem/UnblendedCost,bill/BillingCurrency\n"
            b"line-1,2026-07-10T00:00:00Z,Foundation Models,AmazonBedrock,4.25,USD\n"
        )
        monkeypatch.setattr(enterprise_connectors, "_aws_download", lambda _row: csv_body)
        aws_events, _ = await _aws_events(
            account("aws", secret={}, config={"bucket": "billing"}), start, now
        )
        assert aws_events[0].tool == "bedrock"
        assert aws_events[0].normalized_amount_usd == 4.25
        assert (await probe_connector(account("csv", secret={})))["status"] == "ready_for_import"

    asyncio.run(scenario())
    assert calls.count(("openai", "GET")) == 2
    assert ("anthropic", "GET") in calls
    assert ("google_cloud", "POST") in calls
    assert ("azure", "POST") in calls


def test_import_normalizers_validate_boundaries_and_invoice_projection() -> None:
    now = datetime(2026, 7, 12, tzinfo=UTC)
    events = normalize_import_records(
        [
            None,
            {
                "vendor": "Vendor",
                "cost": "2.25",
                "currency": "EUR",
                "normalized_amount_usd": "2.5",
                "input_tokens": "10",
                "output_tokens": "bad",
                "attribution_confidence": "2",
                "date": "bad-date",
            },
        ],
        vendor="Fallback",
        default_time=now,
        source_priority=2,
        default_granularity="invoice-only",
    )
    assert len(events) == 1
    assert events[0].normalized_amount_usd == 2.5
    assert events[0].attribution_confidence == 1.0
    assert events[0].output_tokens == 0

    costs = parse_cost_csv(
        b"id,cost,currency,date\nrow-1,5.5,USD,2026-07-01T00:00:00Z\n",
        vendor="Vendor",
    )
    assert costs[0].normalized_amount_usd == 5.5
    invoices = parse_invoice_csv(
        b"invoice_number,period_start,period_end,total,currency,status\n"
        b"inv-1,2026-07-01,2026-07-31,9.5,USD,unexpected\n",
        vendor="Vendor",
    )
    assert invoices[0].status == "open"
    projected = invoice_cost_events(invoices)
    assert projected[0].source_event_id == "invoice:inv-1"
    with pytest.raises(ValueError, match="BYTE_IMPORT_HEADER_INVALID"):
        parse_cost_csv(b"", vendor="Vendor")
    with pytest.raises(ValueError, match="BYTE_INVOICE_PERIOD_INVALID"):
        parse_invoice_csv(
            b"invoice_number,period_start,period_end,total\n"
            b"bad,2026-08-01,2026-07-01,1\n",
            vendor="Vendor",
        )


def test_csv_import_deduplicates_and_preserves_currency_without_execution() -> None:
    with TestClient(create_app()) as client:
        headers, _owner = _signup(client)
        connector = client.post(
            "/api/v1/connectors",
            headers=headers,
            json={"provider": "csv", "name": "FOCUS import"},
        )
        assert connector.status_code == 200
        content = (
            b"id,vendor,cost,currency,occurred_at,principal_id\n"
            b"same,=cmd|'/C calc'!A0,12.50,EUR,2026-07-01T00:00:00Z,\n"
            b"same,=cmd|'/C calc'!A0,12.50,EUR,2026-07-01T00:00:00Z,\n"
        )
        imported = client.post(
            f"/api/v1/connectors/{connector.json()['id']}/import",
            headers=headers,
            data={"vendor": "Imported"},
            files={"file": ("focus.csv", content, "text/csv")},
        )
        assert imported.status_code == 200, imported.text
        assert imported.json()["rows_read"] == 2
        assert imported.json()["rows_written"] == 1
        assert imported.json()["rows_deduplicated"] == 1
        reconciliation = client.get(
            "/api/v1/analytics/reconciliation", headers=headers
        )
        assert reconciliation.status_code == 200
        assert reconciliation.json()["unconverted_currencies"] == ["EUR"]


def test_invoice_import_is_authoritative_deduplicated_and_late_adjustable() -> None:
    with TestClient(create_app()) as client:
        headers, _owner = _signup(client)
        connector = client.post(
            "/api/v1/connectors",
            headers=headers,
            json={"provider": "invoice", "name": "Invoice source"},
        )
        assert connector.status_code == 200
        connector_id = connector.json()["id"]

        def import_amount(amount: str) -> dict[str, Any]:
            content = (
                "invoice_number,vendor,period_start,period_end,total,currency,status\n"
                f"INV-001,OpenAI,2026-07-01,2026-07-31,{amount},USD,paid\n"
            ).encode()
            response = client.post(
                f"/api/v1/connectors/{connector_id}/import",
                headers=headers,
                data={"vendor": "OpenAI"},
                files={"file": ("invoice.csv", content, "text/csv")},
            )
            assert response.status_code == 200, response.text
            return response.json()

        assert import_amount("100.00")["rows_written"] == 1
        reconciliation = client.get(
            "/api/v1/analytics/reconciliation", headers=headers
        ).json()
        assert reconciliation["invoice_cost_usd"] == 100.0
        assert reconciliation["reconciled_cost_usd"] == 100.0

        assert import_amount("120.00")["rows_written"] == 1
        assert import_amount("120.00")["rows_deduplicated"] == 1
        reconciliation = client.get(
            "/api/v1/analytics/reconciliation", headers=headers
        ).json()
        assert reconciliation["invoice_cost_usd"] == 120.0
        assert reconciliation["reconciled_cost_usd"] == 120.0

        async def invoice_count() -> int:
            async with SessionLocal() as session:
                return len(
                    list(
                        (
                            await session.execute(
                                select(ByteExternalInvoice).where(
                                    ByteExternalInvoice.external_account_id
                                    == connector_id
                                )
                            )
                        ).scalars()
                    )
                )

        assert asyncio.run(invoice_count()) == 1


def test_raw_content_retention_is_opt_in_and_disable_purges_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BYTE_RUN_RECORDER", "1")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            headers, owner = _signup(client)
            org_id = int(owner["org"]["id"])
            assert owner["org"]["raw_content_retention"] is False

            async def enabled() -> bool:
                async with SessionLocal() as session:
                    return await recorder_enabled_for_org(session, org_id)

            assert asyncio.run(enabled()) is False
            opted_in = client.patch(
                "/api/v1/org/content-retention",
                headers=headers,
                json={"enabled": True},
            )
            assert opted_in.status_code == 200, opted_in.text
            assert asyncio.run(enabled()) is True

            async def seed_raw() -> None:
                async with SessionLocal() as session:
                    context = ByteContextSession(
                        id=str(uuid4()),
                        org_id=org_id,
                        session_hash=uuid4().hex,
                    )
                    session.add(context)
                    await session.flush()
                    session.add(
                        ByteContextNode(
                            org_id=org_id,
                            session_id=context.id,
                            node_digest=uuid4().hex,
                            node_type="checkpoint",
                            source_digest=uuid4().hex,
                            reconstructed_digest=uuid4().hex,
                            payload_cipher='{"role":"user","content":"private"}',
                            metadata_json='{"raw_retained":true}',
                        )
                    )
                    bundle = ByteRunBundle(
                        org_id=org_id,
                        bundle_id=str(uuid4()),
                    )
                    session.add(bundle)
                    await session.flush()
                    session.add(ByteRunTurn(bundle_id=bundle.id, turn_index=0))
                    await session.commit()

            asyncio.run(seed_raw())
            disabled = client.patch(
                "/api/v1/org/content-retention",
                headers=headers,
                json={"enabled": False},
            )
            assert disabled.status_code == 200, disabled.text
            assert disabled.json()["purged_bundles"] == 1
            assert disabled.json()["purged_context_nodes"] == 1
            assert asyncio.run(enabled()) is False

            async def retained_state() -> tuple[int, str, bool]:
                async with SessionLocal() as session:
                    bundles = list(
                        (
                            await session.execute(
                                select(ByteRunBundle).where(
                                    ByteRunBundle.org_id == org_id
                                )
                            )
                        ).scalars()
                    )
                    node = (
                        await session.execute(
                            select(ByteContextNode).where(
                                ByteContextNode.org_id == org_id
                            )
                        )
                    ).scalar_one()
                    organization = await session.get(Organization, org_id)
                    return len(bundles), node.payload_cipher, bool(
                        organization and organization.raw_content_retention
                    )

            assert asyncio.run(retained_state()) == (0, "", False)
    finally:
        get_settings.cache_clear()


async def _seed_enterprise_usage(org_id: int, account_id: str) -> None:
    async with SessionLocal() as session:
        now = datetime.now(UTC)
        session.add_all(
            [
                ByteRequest(
                    org_id=org_id,
                    surface="byte_compatible",
                    selected_alias="model-a",
                    status="ok",
                    raw_cost_usd=10.0,
                    byte_cost_usd=7.0,
                    savings_usd=3.0,
                    measurement_basis="provider_usage_delta",
                    usage_source="provider_reported",
                    quality_result="passed",
                    endpoint_identity_match=True,
                    opportunity_state="optimized",
                    harness="cline",
                ),
                ByteRequest(
                    org_id=org_id,
                    surface="byte_responses",
                    selected_alias="model-a",
                    status="ok",
                    raw_cost_usd=5.0,
                    byte_cost_usd=5.0,
                    savings_usd=0.0,
                    measurement_basis="none",
                    usage_source="usage_untrusted",
                    quality_result="passed",
                    endpoint_identity_match=True,
                    opportunity_state="no_safe_opportunity",
                    no_opportunity_reason="output_dominated",
                    harness="opencode",
                ),
            ]
        )
        for index in range(8):
            session.add(
                ByteExternalCostEvent(
                    id=str(uuid4()),
                    org_id=org_id,
                    external_account_id=account_id,
                    source_event_id=f"daily-{index}",
                    source_priority=2,
                    granularity="workspace-day",
                    vendor="OpenAI",
                    normalized_amount_usd=100.0 if index == 7 else 1.0,
                    source_amount=100.0 if index == 7 else 1.0,
                    source_currency="USD",
                    attribution_confidence=0.5,
                    occurred_at=now - timedelta(days=7 - index),
                )
            )
        await session.commit()


def test_enterprise_admin_analytics_identity_connector_and_calibration_routes() -> None:
    with TestClient(create_app()) as client:
        headers, owner = _signup(client)
        connector = client.post(
            "/api/v1/connectors",
            headers=headers,
            json={"provider": "csv", "name": "Operations import"},
        )
        assert connector.status_code == 200, connector.text
        connector_id = connector.json()["id"]
        asyncio.run(
            _seed_enterprise_usage(int(owner["org"]["id"]), connector_id)
        )

        for path, key in (
            ("/api/v1/analytics/overview", "spend"),
            ("/api/v1/analytics/spend?vendor=OpenAI", "by_vendor"),
            ("/api/v1/analytics/people", "people"),
            ("/api/v1/analytics/tools", "tools"),
            ("/api/v1/analytics/requests?status=ok&tool=cline", "requests"),
            ("/api/v1/analytics/subscriptions", "subscriptions"),
            ("/api/v1/analytics/reconciliation", "reconciled_cost_usd"),
        ):
            response = client.get(path, headers=headers)
            assert response.status_code == 200, response.text
            assert key in response.json()

        service = client.post(
            "/api/v1/principals",
            headers=headers,
            json={
                "principal_type": "service",
                "display_name": "Build service",
                "principal_key": "service:build",
            },
        )
        assert service.status_code == 200, service.text
        other = client.post(
            "/api/v1/principals",
            headers=headers,
            json={
                "principal_type": "service",
                "display_name": "Other service",
                "principal_key": "service:other",
            },
        )
        assert other.status_code == 200, other.text
        principal_id = service.json()["id"]
        team = client.post(
            "/api/v1/teams",
            headers=headers,
            json={"name": "Platform", "manager_principal_id": principal_id},
        )
        assert team.status_code == 200, team.text
        center = client.post(
            "/api/v1/cost-centers",
            headers=headers,
            json={
                "code": "ENG",
                "name": "Engineering",
                "owner_principal_id": principal_id,
            },
        )
        assert center.status_code == 200, center.text
        assert client.get("/api/v1/principals", headers=headers).json()["principals"]
        assert client.get("/api/v1/teams", headers=headers).json()["teams"]
        assert client.get("/api/v1/cost-centers", headers=headers).json()[
            "cost_centers"
        ]

        link_payload = {
            "principal_id": principal_id,
            "source": "oidc",
            "external_subject": "subject-1",
            "confidence": 0.9,
            "attributes": {"tenant": "directory-a"},
        }
        link = client.post(
            "/api/v1/identity-links", headers=headers, json=link_payload
        )
        assert link.status_code == 200, link.text
        duplicate = client.post(
            "/api/v1/identity-links", headers=headers, json=link_payload
        )
        assert duplicate.status_code == 200
        conflict = client.post(
            "/api/v1/identity-links",
            headers=headers,
            json={**link_payload, "principal_id": other.json()["id"]},
        )
        assert conflict.status_code == 409

        invalid_budget = client.post(
            "/api/v1/budgets",
            headers=headers,
            json={
                "name": "Invalid",
                "amount": 10,
                "warning_threshold_pct": 90,
                "critical_threshold_pct": 80,
            },
        )
        assert invalid_budget.status_code == 400

        patched = client.patch(
            f"/api/v1/connectors/{connector_id}",
            headers=headers,
            json={
                "name": "Updated import",
                "secret": {},
                "config": {"lookback_days": 3},
                "scopes": ["import.read"],
                "enabled": True,
            },
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["name"] == "Updated import"
        probe = client.post(
            f"/api/v1/connectors/{connector_id}/test", headers=headers
        )
        assert probe.status_code == 200
        assert probe.json()["status"] == "ready_for_import"
        sync = client.post(
            f"/api/v1/connectors/{connector_id}/sync", headers=headers
        )
        assert sync.status_code == 200
        assert sync.json()["status"] == "failed"

        endpoint = client.post(
            "/api/v1/endpoints",
            headers=headers,
            json={
                "label": "Private calibration",
                "endpoint_url": "https://private.provider.test/v1",
                "secret_key": "private-secret",
                "adapter_profile": "byte_private",
            },
        )
        assert endpoint.status_code == 200, endpoint.text
        base_job = {
            "provider_family": "private",
            "model_revision": "private-model",
            "native_surface": "chat",
            "capability_signature": "capability-a",
            "dimensions": {"endpoint_id": endpoint.json()["id"]},
        }
        missing_method = client.post(
            "/api/v1/optimizations/calibration-jobs",
            headers=headers,
            json={**base_job, "method_id": "missing"},
        )
        assert missing_method.status_code == 400
        exact_method = client.post(
            "/api/v1/optimizations/calibration-jobs",
            headers=headers,
            json={**base_job, "method_id": "byte_exact_work"},
        )
        assert exact_method.status_code == 400
        internal_only = client.post(
            "/api/v1/optimizations/calibration-jobs",
            headers=headers,
            json={**base_job, "method_id": "byte_causal_context"},
        )
        assert internal_only.status_code == 403
        queued = client.post(
            "/api/v1/optimizations/calibration-jobs",
            headers=headers,
            json={
                **base_job,
                "method_id": "byte_cache_lattice",
                "customer_funded": True,
            },
        )
        assert queued.status_code == 200, queued.text
        assert client.get(
            "/api/v1/optimizations/calibration-jobs", headers=headers
        ).json()["jobs"]
        assert "certifications" in client.get(
            "/api/v1/optimizations/certifications", headers=headers
        ).json()
        assert client.get(
            "/api/v1/optimizations/slo", headers=headers
        ).status_code == 200

        deleted = client.delete(
            f"/api/v1/connectors/{connector_id}", headers=headers
        )
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert client.patch(
            f"/api/v1/connectors/{uuid4()}", headers=headers, json={"name": "x"}
        ).status_code == 404


def test_all_traffic_slo_fails_closed_and_budget_alerts_are_evaluated() -> None:
    with TestClient(create_app()) as client:
        headers, owner = _signup(client)
        connector = client.post(
            "/api/v1/connectors",
            headers=headers,
            json={"provider": "csv", "name": "Budget source"},
        ).json()
        asyncio.run(
            _seed_enterprise_usage(int(owner["org"]["id"]), connector["id"])
        )
        overview = client.get("/api/v1/analytics/overview", headers=headers)
        assert overview.status_code == 200
        assert overview.json()["slo"]["cost_reduction_lcb_pct"] == 0.0
        assert overview.json()["slo"]["passing"] is False
        spend = client.get("/api/v1/analytics/spend", headers=headers)
        assert spend.status_code == 200
        assert spend.json()["anomalies"]
        budget = client.post(
            "/api/v1/budgets",
            headers=headers,
            json={
                "name": "AI monthly",
                "scope_type": "organization",
                "period": "monthly",
                "amount": 20.0,
                "currency": "USD",
                "warning_threshold_pct": 50,
                "critical_threshold_pct": 100,
            },
        )
        assert budget.status_code == 200, budget.text
        unsupported_currency = client.post(
            "/api/v1/budgets",
            headers=headers,
            json={
                "name": "EUR without FX",
                "scope_type": "organization",
                "period": "monthly",
                "amount": 20.0,
                "currency": "EUR",
            },
        )
        assert unsupported_currency.status_code == 400
        assert (
            unsupported_currency.json()["detail"]
            == "BYTE_BUDGET_CURRENCY_REQUIRES_VERIFIED_FX"
        )
        budgets = client.get("/api/v1/budgets", headers=headers)
        assert budgets.status_code == 200
        assert budgets.json()["budgets"][0]["spent"] >= 119.0
        assert budgets.json()["budgets"][0]["state"] == "critical"
        assert budgets.json()["open_alerts"][0]["severity"] == "critical"


def test_scim_errors_are_not_nested_and_viewers_are_aggregate_only() -> None:
    with TestClient(create_app()) as client:
        headers, owner = _signup(client)
        unauthorized = client.get("/scim/v2/Users")
        assert unauthorized.status_code == 401
        assert unauthorized.json()["schemas"] == [
            "urn:ietf:params:scim:api:messages:2.0:Error"
        ]
        assert "detail" in unauthorized.json()
        token = client.post(
            "/api/v1/scim-tokens?name=directory", headers=headers
        )
        assert token.status_code == 200
        scim_headers = {"Authorization": f"Bearer {token.json()['token']}"}
        assert client.get(
            "/scim/v2/ServiceProviderConfig", headers=scim_headers
        ).status_code == 200
        assert client.get("/scim/v2/ResourceTypes", headers=scim_headers).json()[
            "totalResults"
        ] == 2
        assert client.get("/scim/v2/Schemas", headers=scim_headers).json()[
            "totalResults"
        ] == 2
        created = client.post(
            "/scim/v2/Users",
            headers=scim_headers,
            json={
                "userName": f"scim-{uuid4().hex[:8]}@byte.local",
                "displayName": "SCIM User",
                "active": True,
            },
        )
        assert created.status_code == 201, created.text
        assert client.get("/scim/v2/Users", headers=scim_headers).status_code == 200
        user_id = created.json()["id"]
        fetched_user = client.get(
            f"/scim/v2/Users/{user_id}", headers=scim_headers
        )
        assert fetched_user.status_code == 200
        patched_user = client.patch(
            f"/scim/v2/Users/{user_id}",
            headers=scim_headers,
            json={
                "Operations": [
                    {"op": "replace", "path": "displayName", "value": "Updated User"},
                    {"op": "replace", "path": "active", "value": False},
                ]
            },
        )
        assert patched_user.status_code == 200, patched_user.text
        assert patched_user.json()["displayName"] == "Updated User"
        assert patched_user.json()["active"] is False
        invalid_group = client.post(
            "/scim/v2/Groups",
            headers=scim_headers,
            json={
                "displayName": "Engineering",
                "members": [{"value": str(uuid4())}],
            },
        )
        assert invalid_group.status_code == 400
        assert invalid_group.json()["detail"] == "Group member is outside this organization"
        group = client.post(
            "/scim/v2/Groups",
            headers=scim_headers,
            json={
                "displayName": "Engineering",
                "members": [{"value": created.json()["id"]}],
            },
        )
        assert group.status_code == 201, group.text
        group_id = group.json()["id"]
        assert client.get(
            "/scim/v2/Groups", headers=scim_headers
        ).json()["totalResults"] == 1
        assert client.get(
            f"/scim/v2/Groups/{group_id}", headers=scim_headers
        ).status_code == 200
        patched_group = client.patch(
            f"/scim/v2/Groups/{group_id}",
            headers=scim_headers,
            json={
                "Operations": [
                    {"op": "replace", "path": "displayName", "value": "Platform"},
                    {
                        "op": "replace",
                        "path": "members",
                        "value": [{"value": user_id}],
                    },
                ]
            },
        )
        assert patched_group.status_code == 200, patched_group.text
        assert patched_group.json()["displayName"] == "Platform"
        duplicate_group = client.post(
            "/scim/v2/Groups",
            headers=scim_headers,
            json={"displayName": "Platform"},
        )
        assert duplicate_group.status_code == 409
        assert client.delete(
            f"/scim/v2/Groups/{group_id}", headers=scim_headers
        ).status_code == 204
        assert client.delete(
            f"/scim/v2/Users/{user_id}", headers=scim_headers
        ).status_code == 204
        assert client.get(
            f"/scim/v2/Users/{user_id}", headers=scim_headers
        ).status_code == 404

        async def viewer_token() -> str:
            async with SessionLocal() as session:
                user = ByteUser(
                    id=str(uuid4()),
                    org_id=int(owner["org"]["id"]),
                    email=f"viewer-{uuid4().hex[:8]}@byte.local",
                    password_hash="x",
                    role="viewer",
                )
                session.add(user)
                await session.commit()
                return access_token_for(user)

        viewer_headers = {"Authorization": f"Bearer {asyncio.run(viewer_token())}"}
        assert client.get("/api/v1/analytics/overview", headers=viewer_headers).status_code == 200
        assert client.get("/api/v1/analytics/people", headers=viewer_headers).status_code == 403


def test_github_connector_paginates_and_reconciles_seats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def fake_request(
        method: str,
        url: str,
        **kwargs: Any,
    ) -> Any:
        _ = method, kwargs
        calls.append(url)
        if url.endswith("/billing/seats"):
            return {
                "total_seats": 2,
                "seats": [
                    {
                        "assignee": {"id": 1, "login": "byte-user"},
                        "last_activity_at": "2026-07-10T00:00:00Z",
                    },
                    {
                        "assignee": {"id": 2, "login": "byte-service"},
                        "last_activity_at": None,
                    },
                ],
            }
        return {"report_end_day": "2026-07-11", "download_links": []}

    monkeypatch.setattr(enterprise_connectors, "_request_json", fake_request)

    with TestClient(create_app()) as client:
        _headers, owner = _signup(client)

        async def scenario() -> None:
            async with SessionLocal() as session:
                account = ByteExternalAccount(
                    id=str(uuid4()),
                    org_id=int(owner["org"]["id"]),
                    provider="github_copilot",
                    name="GitHub Copilot",
                    secret_config='{"token":"secret"}',
                    config_json='{"organization":"byte-org","unit_price":19}',
                )
                session.add(account)
                await session.commit()
                run = await sync_connector(session, account)
                assert run.status == "completed"
                subscription = (
                    await session.execute(
                        select(ByteAiSubscription).where(
                            ByteAiSubscription.external_account_id == account.id
                        )
                    )
                ).scalar_one()
                seats = list(
                    (
                        await session.execute(
                            select(ByteAiSeat).where(
                                ByteAiSeat.subscription_id == subscription.id
                            )
                        )
                    ).scalars()
                )
                assert subscription.purchased_seats == 2
                assert subscription.unit_price == 19
                assert len(seats) == 2

        assert client.portal is not None
        client.portal.call(scenario)
    assert any(url.endswith("/billing/seats") for url in calls)
