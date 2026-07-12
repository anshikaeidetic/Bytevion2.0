from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from byte_api import enterprise_connectors, enterprise_routes
from byte_api.app import create_app
from byte_api.auth import CurrentUser, access_token_for
from byte_api.enterprise_connectors import (
    _bucket_results,
    _config,
    _datetime,
    _digest,
    _integer,
    _number,
    _public_address,
    _secret,
    normalize_connector_scopes,
)
from byte_api.enterprise_connectors import (
    _json as connector_json,
)
from byte_api.enterprise_routes import (
    _budget_matches,
    _budget_period_start,
    _connector_out,
    _cost_lcb,
    _evaluate_budgets,
    _event_visible,
    _forecast_and_anomalies,
    _identity,
    _period,
    _principal_for_user,
    _request_visible,
    _scim_error,
    _scim_group,
    _scim_member_ids,
    _scim_org,
    _scim_user,
    _serialize,
    _sync_out,
    _visibility,
    _visible_team_ids,
)
from byte_api.enterprise_routes import (
    _json as route_json,
)
from byte_api.models import (
    ByteAiSeat,
    ByteAiSubscription,
    ByteAlert,
    ByteBudget,
    ByteConnectorSyncRun,
    ByteExternalAccount,
    ByteExternalCostEvent,
    ByteExternalInvoice,
    BytePrincipal,
    ByteRequest,
    ByteScimToken,
    ByteTeam,
    ByteTeamMembership,
    ByteUser,
)
from fastapi.testclient import TestClient


def _signup(client: TestClient) -> tuple[dict[str, str], dict[str, Any]]:
    suffix = uuid4().hex[:10]
    response = client.post(
        "/api/v1/auth/signup",
        json={
            "email": f"enterprise-edge-{suffix}@byte.local",
            "password": "Byte-password-123",
            "org_name": f"Byte Enterprise Edge {suffix}",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body


def test_connector_primitives_and_ssrf_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 7, 12, tzinfo=UTC)
    assert normalize_connector_scopes("csv", []) == ["import.read"]
    with pytest.raises(ValueError, match="BYTE_CONNECTOR_SCOPE_NOT_ALLOWED"):
        normalize_connector_scopes("csv", ["billing.write"])
    assert connector_json("bad", {"fallback": True}) == {"fallback": True}
    assert len(_digest({"stable": True})) == 64
    assert _datetime(now.replace(tzinfo=None), now).tzinfo is UTC
    assert _datetime(0, now) == datetime(1970, 1, 1, tzinfo=UTC)
    assert _datetime("2026-07-12T00:00:00Z", now).tzinfo is not None
    assert _datetime("not-a-date", now) == now
    assert _number("1.25") == 1.25
    assert _number(object()) == 0.0
    assert _integer("2.8") == 2
    assert _integer("bad") == 0

    account = ByteExternalAccount(
        id="connector",
        org_id=1,
        provider="csv",
        name="Import",
        secret_config="[]",
        config_json="[]",
    )
    with pytest.raises(ValueError, match="BYTE_CONNECTOR_SECRET_INVALID"):
        _secret(account)
    assert _config(account) == {}

    monkeypatch.setattr(
        enterprise_connectors.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(2, 1, 6, "", ("8.8.8.8", 443))],
    )
    assert _public_address("public.example") is True
    monkeypatch.setattr(
        enterprise_connectors.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )
    assert _public_address("private.example") is False
    monkeypatch.setattr(
        enterprise_connectors.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [],
    )
    assert _public_address("empty.example") is False

    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("dns failed")

    monkeypatch.setattr(enterprise_connectors.socket, "getaddrinfo", unavailable)
    assert _public_address("missing.example") is False

    assert _bucket_results([]) == []
    assert _bucket_results({"data": "invalid"}) == []
    assert _bucket_results(
        {
            "buckets": [
                "invalid",
                {"results": [{"value": 1}, "invalid"]},
                {"data": [{"value": 2}]},
                {"value": 3},
            ]
        }
    ) == [
        ({"results": [{"value": 1}, "invalid"]}, {"value": 1}),
        ({"data": [{"value": 2}]}, {"value": 2}),
        ({"value": 3}, {"value": 3}),
    ]


def test_connector_http_retry_and_response_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def __init__(
            self,
            status: int,
            payload: Any = None,
            *,
            retry_after: str = "1",
            invalid_json: bool = False,
        ) -> None:
            self.status_code = status
            self.headers = {"retry-after": retry_after}
            self.payload = payload
            self.invalid_json = invalid_json

        def json(self) -> Any:
            if self.invalid_json:
                raise ValueError("invalid")
            return self.payload

    responses: list[Response] = []

    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def request(self, *_args: Any, **_kwargs: Any) -> Response:
            return responses.pop(0)

    async def accept_url(_provider: str, url: str) -> str:
        return url

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(enterprise_connectors, "validate_connector_url", accept_url)
    monkeypatch.setattr(enterprise_connectors.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(
        enterprise_connectors.httpx,
        "AsyncClient",
        lambda **_kwargs: Client(),
    )

    async def scenario() -> None:
        responses.extend([Response(429, retry_after="invalid"), Response(204)])
        assert (
            await enterprise_connectors._request_json(
                "GET", "https://api.openai.com/v1/test", provider="openai", headers={}
            )
            == {}
        )

        responses.append(Response(200, {"ok": True}))
        assert (
            await enterprise_connectors._request_json(
                "POST",
                "https://api.openai.com/v1/test",
                provider="openai",
                headers={},
                payload={"test": True},
            )
        ) == {"ok": True}

        responses.append(Response(500))
        with pytest.raises(ValueError, match="BYTE_CONNECTOR_UPSTREAM_500"):
            await enterprise_connectors._request_json(
                "GET", "https://api.openai.com/v1/test", provider="openai", headers={}
            )

        responses.append(Response(200, invalid_json=True))
        with pytest.raises(ValueError, match="BYTE_CONNECTOR_RESPONSE_INVALID"):
            await enterprise_connectors._request_json(
                "GET", "https://api.openai.com/v1/test", provider="openai", headers={}
            )

        responses.extend([Response(429), Response(429), Response(429)])
        with pytest.raises(ValueError, match="BYTE_CONNECTOR_RATE_LIMITED"):
            await enterprise_connectors._request_json(
                "GET", "https://api.openai.com/v1/test", provider="openai", headers={}
            )

    import asyncio

    asyncio.run(scenario())


def test_enterprise_policy_helpers_cover_visibility_slo_and_serialization() -> None:
    now = datetime(2026, 7, 12, 12, tzinfo=UTC)
    assert route_json("bad", []) == []
    assert _serialize(None) is None
    assert _serialize(now.replace(tzinfo=None)).endswith("+00:00")
    start, end = _period(999)
    assert 365 <= (end - start).days <= 366

    request = ByteRequest(
        id=1,
        org_id=1,
        principal_id="person-a",
        team_id="team-a",
        tool_id="cline",
        raw_cost_usd=10.0,
        byte_cost_usd=7.0,
        endpoint_identity_match=True,
        quality_result="passed",
        usage_source="provider_usage_delta",
    )
    event = ByteExternalCostEvent(
        id="event",
        org_id=1,
        external_account_id="connector",
        source_event_id="source",
        vendor="Vendor",
        principal_id="person-a",
        team_id="team-a",
        tool="cline",
        occurred_at=now,
    )
    owner = {
        "role": "owner",
        "principal_id": "owner",
        "team_ids": None,
        "redact_identity": False,
    }
    manager = {**owner, "role": "manager", "team_ids": {"team-a"}}
    member = {**owner, "role": "member", "principal_id": "person-a", "team_ids": set()}
    viewer = {**owner, "role": "viewer", "redact_identity": True}
    assert _request_visible(request, owner)
    assert _request_visible(request, manager)
    assert _request_visible(request, member)
    assert not _request_visible(request, viewer)
    assert _event_visible(event, owner)
    assert _event_visible(event, manager)
    assert _event_visible(event, member)
    assert _event_visible(event, viewer)
    assert _identity("", owner) == "unattributed"
    assert _identity("person-a", viewer).startswith("principal-")
    assert _identity("person-a", owner) == "person-a"

    assert _cost_lcb([]) == (0.0, 0.0)
    assert _cost_lcb([request]) == (30.0, 0.0)
    second = ByteRequest(
        id=2,
        org_id=1,
        raw_cost_usd=10.0,
        byte_cost_usd=5.0,
        endpoint_identity_match=True,
        quality_result="passed",
        usage_source="provider_usage_delta",
    )
    point, lcb = _cost_lcb([request, second], rounds=50)
    assert point == 40.0
    assert 30.0 <= lcb <= 50.0
    second.endpoint_identity_match = False
    assert _cost_lcb([request, second], rounds=10)[1] == 0.0

    daily = {f"2026-07-{day:02d}": 1.0 for day in range(1, 15)}
    daily["2026-07-14"] = 20.0
    forecast, anomalies, trend = _forecast_and_anomalies(
        daily, now - timedelta(days=30), now
    )
    assert forecast >= sum(daily.values())
    assert anomalies[-1]["severity"] == "critical"
    assert trend > 0
    assert _forecast_and_anomalies({}, now - timedelta(days=1), now) == (0.0, [], 0.0)

    assert _budget_period_start(now, "weekly").weekday() == 0
    assert _budget_period_start(now, "quarterly").month == 7
    assert _budget_period_start(now, "annual").month == 1
    assert _budget_period_start(now, "monthly").day == 1
    assert _budget_matches("organization", "", request)
    assert _budget_matches("team", "team-a", request)
    assert _budget_matches("principal", "person-a", request)
    assert _budget_matches("tool", "cline", request)
    assert _budget_matches("tool", "cline", event)
    assert not _budget_matches("unknown", "x", request)

    connector = ByteExternalAccount(
        id="connector",
        org_id=1,
        provider="csv",
        name="Import",
        base_url="",
        scopes_json='["import.read"]',
        config_json="{}",
        secret_config="encrypted",
        enabled=True,
        status="connected",
        last_sync_at=now,
        last_error="",
        created_at=now,
    )
    assert _connector_out(connector)["has_secret"] is True
    run = ByteConnectorSyncRun(
        id="run",
        org_id=1,
        external_account_id="connector",
        status="completed",
        rows_read=2,
        rows_written=1,
        rows_deduplicated=1,
        error_code="",
        error_detail="",
        started_at=now,
        completed_at=now,
    )
    assert _sync_out(run)["rows_deduplicated"] == 1
    principal = BytePrincipal(
        id="person-a",
        org_id=1,
        principal_key="person-a@byte.local",
        display_name="Person A",
        email="person-a@byte.local",
        active=True,
        created_at=now,
        updated_at=now,
    )
    assert _scim_user(principal)["userName"] == "person-a@byte.local"
    error = _scim_error(409, "duplicate")
    assert (error.status, error.detail) == (409, "duplicate")


def test_analytics_endpoints_aggregate_populated_enterprise_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    request = ByteRequest(
        id=101,
        org_id=1,
        surface="responses",
        selected_alias="model-a",
        status="error",
        error_code="UPSTREAM_TIMEOUT",
        latency_ms=120,
        ttft_ms=40,
        byte_overhead_ms=2,
        tokens_out=20,
        raw_cost_usd=4.0,
        byte_cost_usd=2.0,
        savings_usd=2.0,
        measurement_basis="provider_usage_delta",
        usage_source="provider_reported",
        quality_result="passed",
        opportunity_state="optimized",
        no_opportunity_reason="",
        method_ids_json='["byte_cache_lattice"]',
        endpoint_identity_match=True,
        harness="cline",
        principal_id="person-a",
        team_id="team-a",
        session_id="session-a",
        tool_id="cline",
        attribution_confidence="exact",
        direct_input_tokens=100,
        actual_input_tokens=50,
        theoretical_saving_ceiling_pct=50.0,
        certification_ids_json='["cert-a"]',
        transform_regions_json='["messages.0"]',
        created_at=now,
    )
    event = ByteExternalCostEvent(
        id="event-a",
        org_id=1,
        external_account_id="account-a",
        source_event_id="source-a",
        source_priority=2,
        granularity="request",
        vendor="OpenAI",
        service="API",
        model="model-a",
        tool="cline",
        principal_id="person-a",
        team_id="team-a",
        request_external_id="request-a",
        source_amount=3.0,
        source_currency="USD",
        normalized_amount_usd=3.0,
        attribution_confidence=1.0,
        occurred_at=now,
        created_at=now,
    )
    principal = BytePrincipal(
        id="person-a",
        org_id=1,
        principal_key="person-a",
        display_name="Person A",
        email="person-a@byte.local",
    )
    subscription_a = ByteAiSubscription(
        id="subscription-a",
        org_id=1,
        source_key="source-a",
        vendor="GitHub",
        product="Copilot",
        unit_price=19.0,
        currency="USD",
        purchased_seats=2,
        status="active",
        renews_at=now + timedelta(days=10),
    )
    subscription_b = ByteAiSubscription(
        id="subscription-b",
        org_id=1,
        source_key="source-b",
        vendor="OpenAI",
        product="Business",
        unit_price=25.0,
        currency="USD",
        purchased_seats=1,
        status="active",
        renews_at=None,
    )
    seats = [
        ByteAiSeat(
            id="seat-a",
            org_id=1,
            subscription_id="subscription-a",
            seat_key="a",
            assignee_email="person-a@byte.local",
            status="assigned",
            last_activity_at=now,
        ),
        ByteAiSeat(
            id="seat-b",
            org_id=1,
            subscription_id="subscription-b",
            seat_key="b",
            assignee_email="person-a@byte.local",
            status="assigned",
            last_activity_at=now - timedelta(days=45),
        ),
    ]
    invoice = ByteExternalInvoice(
        id="invoice-a",
        org_id=1,
        external_account_id="account-a",
        invoice_number="INV-1",
        vendor="OpenAI",
        period_start=now - timedelta(days=1),
        period_end=now + timedelta(days=1),
        source_amount=3.0,
        source_currency="USD",
        normalized_amount_usd=3.0,
        status="paid",
        source_hash="hash",
    )
    connector = ByteExternalAccount(
        id="account-a",
        org_id=1,
        provider="csv",
        name="Original import",
        base_url="",
        secret_config="encrypted",
        config_json="{}",
        scopes_json='["import.read"]',
        cursor_cipher="cursor",
        enabled=True,
        status="connected",
        last_error="",
        created_at=now,
    )

    class Result:
        def __init__(self, rows: list[Any]) -> None:
            self.rows = rows

        def scalars(self) -> list[Any]:
            return self.rows

    class Session:
        def __init__(self, *rows: list[Any]) -> None:
            self.results = [Result(value) for value in rows]

        async def execute(self, _query: Any) -> Result:
            return self.results.pop(0)

    visibility = {
        "role": "owner",
        "principal_id": "owner",
        "team_ids": None,
        "aggregate_only": False,
        "redact_identity": False,
    }

    async def fixed_visibility(_session: Any, _current: CurrentUser) -> dict[str, Any]:
        return visibility

    monkeypatch.setattr(enterprise_routes, "_visibility", fixed_visibility)
    app = create_app()
    current = CurrentUser(id="owner", org_id=1, email="owner@byte.local", role="owner")

    def endpoint(path: str, method: str = "GET") -> Any:
        return next(
            route.endpoint
            for route in app.routes
            if getattr(route, "path", "") == path
            and method in (getattr(route, "methods", set()) or set())
        )

    async def scenario() -> None:
        overview = await endpoint("/api/v1/analytics/overview")(
            days=30,
            session=Session([request], [event]),
            current=current,
        )
        assert overview["spend"]["savings_usd"] == 2.0
        assert overview["requests"]["optimized"] == 1

        spend = await endpoint("/api/v1/analytics/spend")(
            days=30,
            vendor="OpenAI",
            team_id="team-a",
            principal_id="person-a",
            tool="cline",
            model="model-a",
            session=Session([event]),
            current=current,
        )
        assert spend["total_usd"] == 3.0
        assert spend["attribution"]["request"] == 1

        people = await endpoint("/api/v1/analytics/people")(
            days=30,
            session=Session([principal], [request], [event]),
            current=current,
        )
        assert people["people"][0]["display_name"] == "Person A"
        assert people["people"][0]["external_cost_usd"] == 3.0

        tools = await endpoint("/api/v1/analytics/tools")(
            days=30,
            session=Session([request]),
            current=current,
        )
        assert tools["tools"][0]["errors"] == 1

        requests = await endpoint("/api/v1/analytics/requests")(
            limit=10,
            status="error",
            tool="cline",
            principal_id="person-a",
            session=Session([request]),
            current=current,
        )
        assert requests["requests"][0]["methods"] == ["byte_cache_lattice"]
        assert requests["requests"][0]["latency"]["planning_ms"] == 2

        subscriptions = await endpoint("/api/v1/analytics/subscriptions")(
            session=Session([subscription_a, subscription_b], seats),
            current=current,
        )
        assert subscriptions["duplicate_assignees"] == 1
        assert subscriptions["subscriptions"][1]["unused_seats"] == 1

        reconciliation = await endpoint("/api/v1/analytics/reconciliation")(
            days=30,
            session=Session([event], [invoice]),
            current=current,
        )
        assert reconciliation["invoice_cost_usd"] == 3.0
        assert reconciliation["deduplicated_rows"] == 1

        listed = await endpoint("/api/v1/connectors")(
            session=Session([connector]),
            current=current,
        )
        assert listed["connectors"][0]["has_secret"] is True
        assert "openai" in listed["supported_providers"]

        class ConnectorSession:
            async def get(self, _model: Any, _identifier: str) -> ByteExternalAccount:
                return connector

            async def commit(self) -> None:
                return None

        connector_session: Any = ConnectorSession()
        updated = await endpoint(
            "/api/v1/connectors/{connector_id}", "PATCH"
        )(
            connector_id=connector.id,
            payload=enterprise_routes.ConnectorUpdate(
                name="Updated import",
                base_url="",
                secret={},
                config={"lookback_days": 3},
                scopes=["import.read"],
                enabled=False,
            ),
            session=connector_session,
            current=current,
        )
        assert updated["name"] == "Updated import"
        deleted = await endpoint(
            "/api/v1/connectors/{connector_id}", "DELETE"
        )(
            connector_id=connector.id,
            session=connector_session,
            current=current,
        )
        assert deleted == {"deleted": True}
        assert connector.secret_config == ""
        assert connector.cursor_cipher == ""

    import asyncio

    asyncio.run(scenario())


def test_budget_evaluation_covers_alert_lifecycle() -> None:
    now = datetime.now(UTC)
    request = ByteRequest(
        id=201,
        org_id=1,
        byte_cost_usd=4.0,
        created_at=now,
    )
    event = ByteExternalCostEvent(
        id="budget-event",
        org_id=1,
        external_account_id="account",
        source_event_id="budget-source",
        vendor="Vendor",
        normalized_amount_usd=1.0,
        occurred_at=now,
    )
    budgets = [
        ByteBudget(
            id="critical-budget",
            org_id=1,
            name="Critical",
            scope_type="organization",
            scope_id="",
            period="monthly",
            amount=4.0,
            warning_threshold_pct=50.0,
            critical_threshold_pct=100.0,
        ),
        ByteBudget(
            id="warning-budget",
            org_id=1,
            name="Warning",
            scope_type="organization",
            scope_id="",
            period="quarterly",
            amount=10.0,
            warning_threshold_pct=40.0,
            critical_threshold_pct=90.0,
        ),
        ByteBudget(
            id="resolved-budget",
            org_id=1,
            name="Resolved",
            scope_type="organization",
            scope_id="",
            period="annual",
            amount=100.0,
            warning_threshold_pct=80.0,
            critical_threshold_pct=100.0,
        ),
        ByteBudget(
            id="quiet-budget",
            org_id=1,
            name="Quiet",
            scope_type="organization",
            scope_id="",
            period="weekly",
            amount=100.0,
            warning_threshold_pct=80.0,
            critical_threshold_pct=100.0,
        ),
    ]
    warning_alert = ByteAlert(
        id="warning-alert",
        org_id=1,
        budget_id="warning-budget",
        alert_type="budget_threshold",
        severity="critical",
        status="open",
        title="Old warning",
        detail_json="{}",
    )
    resolved_alert = ByteAlert(
        id="resolved-alert",
        org_id=1,
        budget_id="resolved-budget",
        alert_type="budget_threshold",
        severity="warning",
        status="open",
        title="Old alert",
        detail_json="{}",
    )

    class Result:
        def __init__(self, rows: list[Any] | None = None, scalar: Any = None) -> None:
            self.rows = rows or []
            self.scalar = scalar

        def scalars(self) -> list[Any]:
            return self.rows

        def scalar_one_or_none(self) -> Any:
            return self.scalar

    class Session:
        def __init__(self) -> None:
            self.results = [
                Result([request]),
                Result([event]),
                Result(scalar=None),
                Result([request]),
                Result([event]),
                Result(scalar=warning_alert),
                Result([request]),
                Result([event]),
                Result(scalar=resolved_alert),
                Result([request]),
                Result([event]),
                Result(scalar=None),
            ]
            self.added: list[Any] = []
            self.committed = False

        async def execute(self, _query: Any) -> Result:
            return self.results.pop(0)

        def add(self, value: Any) -> None:
            self.added.append(value)

        async def commit(self) -> None:
            self.committed = True

    async def scenario() -> None:
        session: Any = Session()
        result = await _evaluate_budgets(session, 1, budgets)
        assert result["critical-budget"]["state"] == "critical"
        assert result["warning-budget"]["state"] == "warning"
        assert result["resolved-budget"]["state"] == "within_budget"
        assert result["quiet-budget"]["state"] == "within_budget"
        assert len(session.added) == 1
        assert warning_alert.severity == "warning"
        assert resolved_alert.status == "resolved"
        assert resolved_alert.resolved_at is not None
        assert session.committed is True

    import asyncio

    asyncio.run(scenario())


def test_identity_visibility_and_scim_dependency_contracts() -> None:
    now = datetime.now(UTC)
    current = CurrentUser(
        id="current-user",
        org_id=7,
        email="current@byte.local",
        role="manager",
    )
    principal = BytePrincipal(
        id=current.id,
        org_id=current.org_id,
        user_id=current.id,
        principal_key=current.email,
        display_name="Current",
        email=current.email,
    )
    managed = ByteTeam(
        id="managed",
        org_id=7,
        name="Managed",
        manager_principal_id=principal.id,
        external_id="directory-managed",
        created_at=now,
    )
    membership = ByteTeamMembership(
        id=1,
        org_id=7,
        team_id="managed",
        principal_id=principal.id,
        membership_role="manager",
    )

    class Result:
        def __init__(self, rows: list[Any] | None = None, scalar: Any = None) -> None:
            self.rows = rows or []
            self.scalar = scalar

        def scalars(self) -> list[Any]:
            return self.rows

        def scalar_one_or_none(self) -> Any:
            return self.scalar

    class Session:
        def __init__(self, *results: Result) -> None:
            self.results = list(results)
            self.added: list[Any] = []
            self.committed = False

        async def execute(self, _query: Any) -> Result:
            return self.results.pop(0)

        def add(self, value: Any) -> None:
            self.added.append(value)

        async def commit(self) -> None:
            self.committed = True

    async def scenario() -> None:
        missing: Any = Session(Result(scalar=None))
        created = await _principal_for_user(missing, current)
        assert created.id == current.id
        assert missing.added == [created]
        assert missing.committed is True

        existing: Any = Session(Result(scalar=principal))
        assert await _principal_for_user(existing, current) is principal

        owner = CurrentUser("owner", 7, "owner@byte.local", "owner")
        owner_session: Any = Session()
        assert await _visible_team_ids(owner_session, owner) is None
        manager_session: Any = Session(
            Result(scalar=principal),
            Result(["managed"]),
            Result(["delegated"]),
        )
        assert await _visible_team_ids(manager_session, current) == {
            "managed",
            "delegated",
        }
        member = CurrentUser(current.id, 7, current.email, "member")
        member_session: Any = Session(Result(scalar=principal))
        assert await _visible_team_ids(member_session, member) == set()

        viewer = CurrentUser(current.id, 7, current.email, "viewer")
        viewer_session: Any = Session(
            Result(scalar=principal),
            Result(scalar=principal),
        )
        visible = await _visibility(viewer_session, viewer)
        assert visible["aggregate_only"] is True
        assert visible["redact_identity"] is True

        no_token: Any = Session()
        with pytest.raises(enterprise_routes.ScimError, match="required"):
            await _scim_org(None, no_token)
        invalid_token: Any = Session(Result(scalar=None))
        with pytest.raises(enterprise_routes.ScimError, match="invalid"):
            await _scim_org("Bearer invalid", invalid_token)
        expired = ByteScimToken(
            id="expired",
            org_id=7,
            token_hash="hash",
            name="Expired",
            active=True,
            expires_at=now - timedelta(seconds=1),
        )
        expired_session: Any = Session(Result(scalar=expired))
        with pytest.raises(enterprise_routes.ScimError, match="expired"):
            await _scim_org("Bearer expired", expired_session)
        active = ByteScimToken(
            id="active",
            org_id=7,
            token_hash="hash",
            name="Active",
            active=True,
            expires_at=(now + timedelta(days=1)).replace(tzinfo=None),
        )
        active_session: Any = Session(Result(scalar=active))
        assert await _scim_org("Bearer active", active_session) == 7

        group_session: Any = Session(Result([membership]))
        group = await _scim_group(group_session, managed)
        assert group["members"] == [{"value": principal.id}]
        empty_members: Any = Session()
        assert await _scim_member_ids(empty_members, 7, "invalid") == []
        valid_session: Any = Session(Result([principal.id]))
        assert await _scim_member_ids(
            valid_session, 7, [{"value": principal.id}]
        ) == [principal.id]
        invalid_session: Any = Session(Result([]))
        with pytest.raises(enterprise_routes.ScimError, match="outside"):
            await _scim_member_ids(
                invalid_session, 7, [{"value": principal.id}]
            )

    import asyncio

    asyncio.run(scenario())


def test_role_visibility_and_enterprise_route_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app()) as client:
        owner_headers, owner = _signup(client)
        org_id = int(owner["org"]["id"])

        async def seed_roles() -> dict[str, str]:
            from byte_api.db import SessionLocal

            async with SessionLocal() as session:
                users: dict[str, ByteUser] = {}
                for role in ("manager", "member", "billing", "viewer"):
                    user = ByteUser(
                        id=str(uuid4()),
                        org_id=org_id,
                        email=f"{role}-{uuid4().hex[:8]}@byte.local",
                        password_hash="x",
                        role=role,
                    )
                    users[role] = user
                    session.add(user)
                    session.add(
                        BytePrincipal(
                            id=user.id,
                            org_id=org_id,
                            user_id=user.id,
                            principal_key=user.email,
                            display_name=role.title(),
                            email=user.email,
                        )
                    )
                managed = ByteTeam(
                    id=str(uuid4()),
                    org_id=org_id,
                    name="Managed",
                    manager_principal_id=users["manager"].id,
                )
                delegated = ByteTeam(
                    id=str(uuid4()),
                    org_id=org_id,
                    name="Delegated",
                )
                session.add_all([managed, delegated])
                await session.flush()
                session.add_all(
                    [
                        ByteTeamMembership(
                            org_id=org_id,
                            team_id=delegated.id,
                            principal_id=users["manager"].id,
                            membership_role="manager",
                        ),
                        ByteTeamMembership(
                            org_id=org_id,
                            team_id=managed.id,
                            principal_id=users["member"].id,
                            membership_role="member",
                        ),
                        ByteRequest(
                            org_id=org_id,
                            surface="chat",
                            status="ok",
                            principal_id=users["member"].id,
                            team_id=managed.id,
                            tool_id="cline",
                            harness="cline",
                            raw_cost_usd=2.0,
                            byte_cost_usd=1.0,
                            savings_usd=1.0,
                        ),
                        ByteBudget(
                            id=str(uuid4()),
                            org_id=org_id,
                            name="Managed budget",
                            scope_type="team",
                            scope_id=managed.id,
                            period="weekly",
                            amount=10.0,
                            currency="USD",
                        ),
                    ]
                )
                tokens = {role: access_token_for(user) for role, user in users.items()}
                await session.commit()
                return tokens

        tokens = client.portal.call(seed_roles)
        headers = {
            role: {"Authorization": f"Bearer {token}"}
            for role, token in tokens.items()
        }
        assert len(client.get("/api/v1/teams", headers=headers["manager"]).json()["teams"]) == 2
        assert len(client.get("/api/v1/teams", headers=headers["member"]).json()["teams"]) == 1
        assert client.get("/api/v1/analytics/requests", headers=headers["manager"]).status_code == 200
        assert client.get("/api/v1/analytics/people", headers=headers["member"]).status_code == 200
        assert client.get("/api/v1/budgets", headers=headers["manager"]).status_code == 200
        assert client.get("/api/v1/budgets", headers=headers["member"]).status_code == 403
        assert client.get("/api/v1/analytics/reconciliation", headers=headers["member"]).status_code == 403
        billing_people = client.get("/api/v1/principals", headers=headers["billing"])
        assert billing_people.status_code == 200
        assert all(row["display_name"] == "Redacted" for row in billing_people.json()["principals"])
        assert client.get("/api/v1/analytics/overview", headers=headers["viewer"]).status_code == 200
        assert client.get("/api/v1/analytics/tools", headers=headers["viewer"]).status_code == 200
        assert client.get("/api/v1/analytics/requests", headers=headers["viewer"]).status_code == 403
        assert client.get("/api/v1/principals", headers=headers["viewer"]).status_code == 403

        assert client.post(
            "/api/v1/connectors",
            headers=owner_headers,
            json={"provider": "unsupported", "name": "Bad"},
        ).status_code == 400
        assert client.post(
            "/api/v1/connectors",
            headers=owner_headers,
            json={"provider": "csv", "name": "Bad scope", "scopes": ["billing.write"]},
        ).status_code == 400
        assert client.post(
            "/api/v1/principals",
            headers=owner_headers,
            json={"principal_type": "robot", "display_name": "Invalid"},
        ).status_code == 400
        assert client.post(
            "/api/v1/identity-links",
            headers=owner_headers,
            json={
                "principal_id": str(uuid4()),
                "source": "oidc",
                "external_subject": "missing",
            },
        ).status_code == 404
        assert client.post(
            "/api/v1/cost-centers",
            headers=owner_headers,
            json={
                "code": "BAD",
                "name": "Bad",
                "owner_principal_id": str(uuid4()),
            },
        ).status_code == 400

        async def failing_probe(_account: ByteExternalAccount) -> dict[str, Any]:
            raise ValueError("BYTE_CONNECTOR_SECRET_REQUIRED")

        monkeypatch.setattr(enterprise_routes, "test_connector", failing_probe)
        connector = client.post(
            "/api/v1/connectors",
            headers=owner_headers,
            json={"provider": "openai", "name": "Probe"},
        )
        assert connector.status_code == 200, connector.text
        connector_id = connector.json()["id"]
        assert client.post(
            f"/api/v1/connectors/{connector_id}/test", headers=owner_headers
        ).status_code == 400
        assert client.post(
            f"/api/v1/connectors/{connector_id}/import",
            headers=owner_headers,
            files={"file": ("cost.csv", b"date,cost\n", "text/csv")},
        ).status_code == 404
        assert client.post(
            f"/api/v1/connectors/{uuid4()}/sync", headers=owner_headers
        ).status_code == 404

        token = client.post(
            "/api/v1/scim-tokens?name=edge-directory", headers=owner_headers
        ).json()["token"]
        scim = {"Authorization": f"Bearer {token}"}
        assert client.get(
            '/scim/v2/Users?filter=displayName%20eq%20"bad"', headers=scim
        ).status_code == 400
        assert client.post(
            "/scim/v2/Users", headers=scim, json={"displayName": "Missing name"}
        ).status_code == 400
        for path in (f"/scim/v2/Users/{uuid4()}", f"/scim/v2/Groups/{uuid4()}"):
            assert client.get(path, headers=scim).status_code == 404
            assert client.patch(path, headers=scim, json={"Operations": []}).status_code == 404
            assert client.delete(path, headers=scim).status_code == 404
        assert client.post(
            "/scim/v2/Groups", headers=scim, json={"displayName": ""}
        ).status_code == 400
