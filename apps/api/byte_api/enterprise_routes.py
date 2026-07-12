from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
import secrets
import statistics
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import CurrentUser, require_admin, require_user
from .db import get_session
from .enterprise_connectors import (
    CONNECTOR_SCOPES,
    SUPPORTED_CONNECTORS,
    import_connector_events,
    normalize_connector_scopes,
    sync_connector,
    test_connector,
    validate_connector_url,
)
from .exact_optimization import PairedMeasurement, evaluate_portfolio_window
from .models import (
    ByteAiSeat,
    ByteAiSubscription,
    ByteAlert,
    ByteBudget,
    ByteCalibrationJob,
    ByteConnectorSyncRun,
    ByteCostCenter,
    ByteExternalAccount,
    ByteExternalCostEvent,
    ByteExternalInvoice,
    ByteIdentityLink,
    ByteMethodCertification,
    ByteOptimizationPairedSample,
    BytePrincipal,
    ByteRequest,
    ByteScimToken,
    ByteTeam,
    ByteTeamMembership,
)


class ConnectorCreate(BaseModel):
    provider: str
    name: str = Field(min_length=1, max_length=160)
    base_url: str = Field(default="", max_length=500)
    secret: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    scopes: list[str] = Field(default_factory=list)


class ConnectorUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    base_url: str | None = Field(default=None, max_length=500)
    secret: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    scopes: list[str] | None = None
    enabled: bool | None = None


class PrincipalCreate(BaseModel):
    principal_type: str = "person"
    display_name: str = Field(min_length=1, max_length=160)
    email: str = Field(default="", max_length=320)
    principal_key: str = Field(default="", max_length=160)


class TeamCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    manager_principal_id: str = ""


class CostCenterCreate(BaseModel):
    code: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=160)
    owner_principal_id: str = ""


class BudgetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    scope_type: str = "organization"
    scope_id: str = ""
    period: str = "monthly"
    amount: float = Field(ge=0)
    currency: str = "USD"
    warning_threshold_pct: float = Field(default=80.0, ge=0, le=1000)
    critical_threshold_pct: float = Field(default=100.0, ge=0, le=1000)


class IdentityLinkCreate(BaseModel):
    principal_id: str
    source: str = Field(pattern=r"^(oidc|saml|scim|provider|csv)$")
    external_subject: str = Field(min_length=1, max_length=320)
    confidence: float = Field(default=1.0, ge=0, le=1)
    attributes: dict[str, Any] = Field(default_factory=dict)


class CalibrationCreate(BaseModel):
    method_id: str
    provider_family: str
    model_revision: str
    native_surface: str = "chat"
    capability_signature: str
    credential_env_name: str = ""
    customer_funded: bool = False
    dimensions: dict[str, Any]


def _json(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw or "")
    except (TypeError, ValueError):
        return fallback


def _serialize(value: datetime | None) -> str | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=UTC)).isoformat()


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _period(days: int) -> tuple[datetime, datetime]:
    end = datetime.now(UTC)
    return end - timedelta(days=max(1, min(366, days))), end


async def _principal_for_user(
    session: AsyncSession,
    current: CurrentUser,
) -> BytePrincipal:
    principal = (
        await session.execute(
            select(BytePrincipal).where(
                BytePrincipal.org_id == current.org_id,
                BytePrincipal.user_id == current.id,
            )
        )
    ).scalar_one_or_none()
    if principal is not None:
        return principal
    principal = BytePrincipal(
        id=current.id,
        org_id=current.org_id,
        user_id=current.id,
        principal_key=current.email.lower(),
        display_name=current.email,
        email=current.email,
        principal_type="person",
    )
    session.add(principal)
    await session.commit()
    return principal


async def _visible_team_ids(
    session: AsyncSession,
    current: CurrentUser,
) -> set[str] | None:
    if current.role in {"owner", "admin", "billing"}:
        return None
    principal = await _principal_for_user(session, current)
    if current.role == "manager":
        managed = list(
            (
                await session.execute(
                    select(ByteTeam.id).where(
                        ByteTeam.org_id == current.org_id,
                        ByteTeam.manager_principal_id == principal.id,
                    )
                )
            ).scalars()
        )
        memberships = list(
            (
                await session.execute(
                    select(ByteTeamMembership.team_id).where(
                        ByteTeamMembership.org_id == current.org_id,
                        ByteTeamMembership.principal_id == principal.id,
                        ByteTeamMembership.membership_role == "manager",
                    )
                )
            ).scalars()
        )
        return set(managed + memberships)
    return set()


async def _visibility(
    session: AsyncSession,
    current: CurrentUser,
) -> dict[str, Any]:
    principal = await _principal_for_user(session, current)
    return {
        "role": current.role,
        "principal_id": principal.id,
        "team_ids": await _visible_team_ids(session, current),
        "aggregate_only": current.role == "viewer",
        "redact_identity": current.role in {"billing", "viewer"},
    }


def _request_visible(row: ByteRequest, visibility: dict[str, Any]) -> bool:
    role = visibility["role"]
    if role in {"owner", "admin", "billing"}:
        return True
    if role == "manager":
        return bool(row.team_id and row.team_id in visibility["team_ids"])
    if role == "member":
        return row.principal_id == visibility["principal_id"]
    return False


def _event_visible(row: ByteExternalCostEvent, visibility: dict[str, Any]) -> bool:
    role = visibility["role"]
    if role in {"owner", "admin", "billing", "viewer"}:
        return True
    if role == "manager":
        return bool(row.team_id and row.team_id in visibility["team_ids"])
    return row.principal_id == visibility["principal_id"]


def _identity(value: str, visibility: dict[str, Any]) -> str:
    if not value:
        return "unattributed"
    if visibility["redact_identity"]:
        return f"principal-{hashlib.sha256(value.encode()).hexdigest()[:10]}"
    return value


def _cost_lcb(rows: list[ByteRequest], rounds: int = 2000) -> tuple[float, float]:
    if not rows:
        return 0.0, 0.0

    def reduction(sample: list[ByteRequest]) -> float:
        direct = sum(max(0.0, row.raw_cost_usd) for row in sample)
        byte = sum(max(0.0, row.byte_cost_usd) for row in sample)
        return (direct - byte) / direct * 100.0 if direct > 0 else 0.0

    point = reduction(rows)
    evidence_invalid = any(
        not row.endpoint_identity_match
        or row.quality_result == "failed"
        or row.usage_source == "usage_untrusted"
        for row in rows
    )
    if evidence_invalid:
        return point, 0.0
    if len(rows) < 2:
        return point, 0.0
    seed = int(hashlib.sha256("|".join(str(row.id) for row in rows).encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    estimates = []
    for _ in range(rounds):
        estimates.append(reduction([rows[rng.randrange(len(rows))] for _ in rows]))
    estimates.sort()
    return point, estimates[max(0, int(len(estimates) * 0.05) - 1)]


def _connector_out(account: ByteExternalAccount) -> dict[str, Any]:
    return {
        "id": account.id,
        "provider": account.provider,
        "name": account.name,
        "base_url": account.base_url,
        "scopes": _json(account.scopes_json, []),
        "config": _json(account.config_json, {}),
        "enabled": account.enabled,
        "status": account.status,
        "has_secret": bool(account.secret_config),
        "last_sync_at": _serialize(account.last_sync_at),
        "last_error": account.last_error,
        "created_at": _serialize(account.created_at),
    }


def _sync_out(run: ByteConnectorSyncRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "status": run.status,
        "rows_read": run.rows_read,
        "rows_written": run.rows_written,
        "rows_deduplicated": run.rows_deduplicated,
        "error_code": run.error_code,
        "error_detail": run.error_detail,
        "started_at": _serialize(run.started_at),
        "completed_at": _serialize(run.completed_at),
    }


class ScimError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _scim_error(status: int, detail: str) -> ScimError:
    return ScimError(status, detail)


def _forecast_and_anomalies(
    daily: dict[str, float], start: datetime, end: datetime
) -> tuple[float, list[dict[str, Any]], float]:
    values = [float(value) for _day, value in sorted(daily.items())]
    total = sum(values)
    elapsed_days = max(1.0, (end - start).total_seconds() / 86400.0)
    recent = values[-7:] if values else []
    recent_rate = sum(recent) / len(recent) if recent else 0.0
    forecast = recent_rate * elapsed_days
    prior = values[-14:-7]
    prior_rate = sum(prior) / len(prior) if prior else 0.0
    trend_pct = (
        (recent_rate - prior_rate) / prior_rate * 100.0
        if prior_rate > 0
        else 0.0
    )
    anomalies: list[dict[str, Any]] = []
    if len(values) >= 7:
        baseline = statistics.median(values)
        deviations = [abs(value - baseline) for value in values]
        mad = statistics.median(deviations)
        threshold = baseline + max(3.0 * mad, baseline * 0.5, 0.01)
        anomalies = [
            {
                "date": day,
                "cost_usd": value,
                "baseline_usd": baseline,
                "severity": "critical" if value > threshold * 1.5 else "warning",
            }
            for day, value in sorted(daily.items())
            if value > threshold
        ][-20:]
    return max(total, forecast), anomalies, trend_pct


def _budget_period_start(now: datetime, period: str) -> datetime:
    if period == "weekly":
        return (now - timedelta(days=now.weekday())).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
    if period == "quarterly":
        month = ((now.month - 1) // 3) * 3 + 1
        return now.replace(month=month, day=1, hour=0, minute=0, second=0, microsecond=0)
    if period == "annual":
        return now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _budget_matches(scope_type: str, scope_id: str, row: Any) -> bool:
    if scope_type == "organization":
        return True
    field = {
        "team": "team_id",
        "principal": "principal_id",
        "cost_center": "cost_center_id",
        "tool": "tool_id" if isinstance(row, ByteRequest) else "tool",
    }.get(scope_type)
    return bool(field and str(getattr(row, field, "") or "") == scope_id)


async def _evaluate_budgets(
    session: AsyncSession, org_id: int, budgets: list[ByteBudget]
) -> dict[str, dict[str, Any]]:
    now = datetime.now(UTC)
    utilization: dict[str, dict[str, Any]] = {}
    for budget in budgets:
        start = _budget_period_start(now, budget.period)
        requests = list(
            (
                await session.execute(
                    select(ByteRequest).where(
                        ByteRequest.org_id == org_id,
                        ByteRequest.created_at >= start,
                    )
                )
            ).scalars()
        )
        events = list(
            (
                await session.execute(
                    select(ByteExternalCostEvent).where(
                        ByteExternalCostEvent.org_id == org_id,
                        ByteExternalCostEvent.occurred_at >= start,
                    )
                )
            ).scalars()
        )
        spent = sum(
            max(0.0, row.byte_cost_usd)
            for row in requests
            if _budget_matches(budget.scope_type, budget.scope_id, row)
        ) + sum(
            max(0.0, row.normalized_amount_usd)
            for row in events
            if _budget_matches(budget.scope_type, budget.scope_id, row)
        )
        percent_used = spent / budget.amount * 100.0 if budget.amount > 0 else 0.0
        severity = (
            "critical"
            if percent_used >= budget.critical_threshold_pct
            else "warning"
            if percent_used >= budget.warning_threshold_pct
            else ""
        )
        open_alert = (
            await session.execute(
                select(ByteAlert).where(
                    ByteAlert.org_id == org_id,
                    ByteAlert.budget_id == budget.id,
                    ByteAlert.status == "open",
                )
            )
        ).scalar_one_or_none()
        if severity and open_alert is None:
            session.add(
                ByteAlert(
                    id=str(uuid4()),
                    org_id=org_id,
                    budget_id=budget.id,
                    alert_type="budget_threshold",
                    severity=severity,
                    status="open",
                    title=f"{budget.name} reached {percent_used:.1f}%",
                    detail_json=json.dumps(
                        {"spent": spent, "budget": budget.amount, "percent": percent_used},
                        sort_keys=True,
                    ),
                )
            )
        elif severity and open_alert is not None:
            open_alert.severity = severity
            open_alert.title = f"{budget.name} reached {percent_used:.1f}%"
            open_alert.detail_json = json.dumps(
                {"spent": spent, "budget": budget.amount, "percent": percent_used},
                sort_keys=True,
            )
        elif open_alert is not None:
            open_alert.status = "resolved"
            open_alert.resolved_at = now
        utilization[budget.id] = {
            "spent": spent,
            "remaining": max(0.0, budget.amount - spent),
            "percent_used": percent_used,
            "state": severity or "within_budget",
            "period_start": start.isoformat(),
        }
    await session.commit()
    return utilization


async def _scim_org(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> int:
    parts = str(authorization or "").split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise _scim_error(401, "SCIM bearer token required")
    token_hash = hashlib.sha256(parts[1].encode()).hexdigest()
    token = (
        await session.execute(
            select(ByteScimToken).where(
                ByteScimToken.token_hash == token_hash,
                ByteScimToken.active.is_(True),
            )
        )
    ).scalar_one_or_none()
    if token is None:
        raise _scim_error(401, "SCIM bearer token invalid")
    expires_at = token.expires_at
    if expires_at is not None:
        expires_at = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=UTC)
        if expires_at <= datetime.now(UTC):
            raise _scim_error(401, "SCIM bearer token expired")
    return token.org_id


def _scim_user(principal: BytePrincipal) -> dict[str, Any]:
    return {
        "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
        "id": principal.id,
        "externalId": principal.principal_key,
        "userName": principal.email or principal.principal_key,
        "displayName": principal.display_name,
        "active": principal.active,
        "emails": [{"value": principal.email, "primary": True}] if principal.email else [],
        "meta": {
            "resourceType": "User",
            "created": _serialize(principal.created_at),
            "lastModified": _serialize(principal.updated_at),
        },
    }


async def _scim_group(
    session: AsyncSession,
    team: ByteTeam,
) -> dict[str, Any]:
    memberships = list(
        (
            await session.execute(
                select(ByteTeamMembership).where(ByteTeamMembership.team_id == team.id)
            )
        ).scalars()
    )
    return {
        "schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"],
        "id": team.id,
        "externalId": team.external_id,
        "displayName": team.name,
        "members": [{"value": row.principal_id} for row in memberships],
        "meta": {"resourceType": "Group", "created": _serialize(team.created_at)},
    }


async def _scim_member_ids(
    session: AsyncSession,
    org_id: int,
    members: Any,
) -> list[str]:
    requested = {
        str(member.get("value") or "")
        for member in members
        if isinstance(member, dict) and str(member.get("value") or "")
    } if isinstance(members, list) else set()
    if not requested:
        return []
    valid = set(
        (
            await session.execute(
                select(BytePrincipal.id).where(
                    BytePrincipal.org_id == org_id,
                    BytePrincipal.id.in_(requested),
                )
            )
        ).scalars()
    )
    if valid != requested:
        raise _scim_error(400, "Group member is outside this organization")
    return sorted(valid)


def register_enterprise_routes(app: FastAPI) -> None:
    @app.exception_handler(ScimError)
    async def scim_exception_handler(_request: Request, exc: ScimError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={
                "schemas": ["urn:ietf:params:scim:api:messages:2.0:Error"],
                "status": str(exc.status),
                "detail": exc.detail,
            },
            media_type="application/scim+json",
        )
    @app.get("/api/v1/analytics/overview")
    async def analytics_overview(
        days: int = Query(default=30, ge=1, le=366),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        start, end = _period(days)
        visibility = await _visibility(session, current)
        requests = list(
            (
                await session.execute(
                    select(ByteRequest).where(
                        ByteRequest.org_id == current.org_id,
                        ByteRequest.created_at >= start,
                    )
                )
            ).scalars()
        )
        requests = [row for row in requests if _request_visible(row, visibility) or visibility["aggregate_only"]]
        events = list(
            (
                await session.execute(
                    select(ByteExternalCostEvent).where(
                        ByteExternalCostEvent.org_id == current.org_id,
                        ByteExternalCostEvent.occurred_at >= start,
                    )
                )
            ).scalars()
        )
        events = [row for row in events if _event_visible(row, visibility)]
        point, lcb = _cost_lcb(requests)
        direct_spend = sum(max(0.0, row.raw_cost_usd) for row in requests)
        byte_spend = sum(max(0.0, row.byte_cost_usd) for row in requests)
        external_spend = sum(max(0.0, row.normalized_amount_usd) for row in events)
        eligible = sum(1 for row in requests if row.opportunity_state == "optimized")
        return {
            "period": {"start": start.isoformat(), "end": end.isoformat()},
            "spend": {
                "byte_traffic_usd": byte_spend,
                "direct_counterfactual_usd": direct_spend,
                "external_usd": external_spend,
                "total_observed_usd": byte_spend + external_spend,
                "savings_usd": max(0.0, direct_spend - byte_spend),
            },
            "slo": {
                "weighted_cost_reduction_pct": point,
                "cost_reduction_lcb_pct": lcb,
                "target_lcb_pct": 25.0,
                "passing": lcb >= 25.0,
            },
            "requests": {
                "total": len(requests),
                "optimized": eligible,
                "eligibility_rate_pct": eligible / len(requests) * 100.0 if requests else 0.0,
                "quality_regressions": sum(1 for row in requests if row.quality_result == "failed"),
                "endpoint_mismatches": sum(1 for row in requests if not row.endpoint_identity_match),
            },
            "source_freshness": {
                "latest_external_event": max((_serialize(row.occurred_at) for row in events), default=None),
                "connected_sources": len({row.external_account_id for row in events}),
            },
        }

    @app.get("/api/v1/analytics/spend")
    async def analytics_spend(
        days: int = Query(default=30, ge=1, le=366),
        vendor: str = "",
        team_id: str = "",
        principal_id: str = "",
        tool: str = "",
        model: str = "",
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        start, end = _period(days)
        visibility = await _visibility(session, current)
        events = list(
            (
                await session.execute(
                    select(ByteExternalCostEvent).where(
                        ByteExternalCostEvent.org_id == current.org_id,
                        ByteExternalCostEvent.occurred_at >= start,
                    )
                )
            ).scalars()
        )
        events = [
            row
            for row in events
            if _event_visible(row, visibility)
            and (not vendor or row.vendor.lower() == vendor.lower())
            and (not team_id or row.team_id == team_id)
            and (not principal_id or row.principal_id == principal_id)
            and (not tool or row.tool == tool)
            and (not model or row.model == model)
        ]
        grouped: dict[str, float] = defaultdict(float)
        daily: dict[str, float] = defaultdict(float)
        for row in events:
            grouped[row.vendor or "Unattributed"] += max(0.0, row.normalized_amount_usd)
            day = (row.occurred_at if row.occurred_at.tzinfo else row.occurred_at.replace(tzinfo=UTC)).date().isoformat()
            daily[day] += max(0.0, row.normalized_amount_usd)
        forecast, anomalies, trend_pct = _forecast_and_anomalies(daily, start, end)
        return {
            "period": {"start": start.isoformat(), "end": end.isoformat()},
            "total_usd": sum(grouped.values()),
            "forecast_usd": forecast,
            "trend_pct": trend_pct,
            "by_vendor": [{"vendor": key, "cost_usd": value} for key, value in sorted(grouped.items(), key=lambda item: item[1], reverse=True)],
            "daily": [{"date": key, "cost_usd": value} for key, value in sorted(daily.items())],
            "anomalies": anomalies,
            "unconverted_rows": sum(1 for row in events if row.source_currency != "USD" and row.normalized_amount_usd == 0),
            "attribution": {
                "request": sum(1 for row in events if row.granularity == "request"),
                "user_hour": sum(1 for row in events if row.granularity == "user-hour"),
                "workspace_day": sum(1 for row in events if row.granularity == "workspace-day"),
                "invoice_only": sum(1 for row in events if row.granularity == "invoice-only"),
                "average_confidence": (
                    sum(row.attribution_confidence for row in events) / len(events)
                    if events
                    else 0.0
                ),
            },
        }

    @app.get("/api/v1/analytics/people")
    async def analytics_people(
        days: int = Query(default=30, ge=1, le=366),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        visibility = await _visibility(session, current)
        if visibility["aggregate_only"]:
            raise HTTPException(status_code=403, detail="BYTE_AGGREGATE_ONLY_ROLE")
        start, _end = _period(days)
        principals = list(
            (
                await session.execute(
                    select(BytePrincipal).where(BytePrincipal.org_id == current.org_id)
                )
            ).scalars()
        )
        requests = list(
            (
                await session.execute(
                    select(ByteRequest).where(
                        ByteRequest.org_id == current.org_id,
                        ByteRequest.created_at >= start,
                    )
                )
            ).scalars()
        )
        requests = [row for row in requests if _request_visible(row, visibility)]
        events = list(
            (
                await session.execute(
                    select(ByteExternalCostEvent).where(
                        ByteExternalCostEvent.org_id == current.org_id,
                        ByteExternalCostEvent.occurred_at >= start,
                    )
                )
            ).scalars()
        )
        events = [row for row in events if _event_visible(row, visibility)]
        by_principal: dict[str, dict[str, float | int]] = defaultdict(lambda: {"requests": 0, "byte_cost_usd": 0.0, "external_cost_usd": 0.0, "savings_usd": 0.0})
        for row in requests:
            key = row.principal_id or "unattributed"
            by_principal[key]["requests"] += 1
            by_principal[key]["byte_cost_usd"] += row.byte_cost_usd
            by_principal[key]["savings_usd"] += row.savings_usd
        for row in events:
            by_principal[row.principal_id or "unattributed"]["external_cost_usd"] += row.normalized_amount_usd
        principal_map = {row.id: row for row in principals}
        return {
            "people": [
                {
                    "principal_id": _identity(key, visibility),
                    "display_name": "Redacted" if visibility["redact_identity"] else principal_map.get(key).display_name if key in principal_map else "Unattributed",
                    **values,
                }
                for key, values in sorted(by_principal.items(), key=lambda item: float(item[1]["byte_cost_usd"]) + float(item[1]["external_cost_usd"]), reverse=True)
            ]
        }

    @app.get("/api/v1/analytics/tools")
    async def analytics_tools(
        days: int = Query(default=30, ge=1, le=366),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        visibility = await _visibility(session, current)
        start, _end = _period(days)
        requests = list(
            (
                await session.execute(
                    select(ByteRequest).where(
                        ByteRequest.org_id == current.org_id,
                        ByteRequest.created_at >= start,
                    )
                )
            ).scalars()
        )
        grouped: dict[str, dict[str, float | int]] = defaultdict(lambda: {"requests": 0, "cost_usd": 0.0, "savings_usd": 0.0, "errors": 0})
        for row in requests:
            if not (_request_visible(row, visibility) or visibility["aggregate_only"]):
                continue
            key = row.tool_id or row.harness or "unattributed"
            grouped[key]["requests"] += 1
            grouped[key]["cost_usd"] += row.byte_cost_usd
            grouped[key]["savings_usd"] += row.savings_usd
            grouped[key]["errors"] += int(row.status != "ok")
        return {"tools": [{"tool": key, **value} for key, value in sorted(grouped.items(), key=lambda item: int(item[1]["requests"]), reverse=True)]}

    @app.get("/api/v1/analytics/requests")
    async def analytics_requests(
        limit: int = Query(default=100, ge=1, le=500),
        status: str = "",
        tool: str = "",
        principal_id: str = "",
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        visibility = await _visibility(session, current)
        if visibility["aggregate_only"]:
            raise HTTPException(status_code=403, detail="BYTE_AGGREGATE_ONLY_ROLE")
        rows = list(
            (
                await session.execute(
                    select(ByteRequest)
                    .where(ByteRequest.org_id == current.org_id)
                    .order_by(ByteRequest.created_at.desc())
                    .limit(limit * 4)
                )
            ).scalars()
        )
        rows = [
            row
            for row in rows
            if _request_visible(row, visibility)
            and (not status or row.status == status)
            and (not tool or row.tool_id == tool or row.harness == tool)
            and (not principal_id or row.principal_id == principal_id)
        ][:limit]
        return {
            "requests": [
                {
                    "id": row.id,
                    "created_at": _serialize(row.created_at),
                    "status": row.status,
                    "error_code": row.error_code,
                    "surface": row.surface,
                    "model": row.selected_alias,
                    "harness": row.harness,
                    "tool": row.tool_id,
                    "principal_id": _identity(row.principal_id, visibility),
                    "team_id": row.team_id,
                    "session_id": row.session_id,
                    "tokens": {"direct_input": row.direct_input_tokens, "actual_input": row.actual_input_tokens, "output": row.tokens_out},
                    "cost": {"direct_usd": row.raw_cost_usd, "byte_usd": row.byte_cost_usd, "savings_usd": row.savings_usd},
                    "latency": {"ttft_ms": row.ttft_ms, "total_ms": row.latency_ms, "planning_ms": max(0, row.byte_overhead_ms)},
                    "methods": _json(row.method_ids_json, []),
                    "certification_ids": _json(row.certification_ids_json, []),
                    "transform_regions": _json(row.transform_regions_json, []),
                    "measurement_basis": row.measurement_basis,
                    "usage_state": row.usage_source,
                    "opportunity_ceiling_pct": row.theoretical_saving_ceiling_pct,
                    "no_opportunity_reason": row.no_opportunity_reason,
                    "quality_result": row.quality_result,
                    "endpoint_identity_match": row.endpoint_identity_match,
                    "attribution_confidence": row.attribution_confidence,
                }
                for row in rows
            ]
        }

    @app.get("/api/v1/analytics/subscriptions")
    async def analytics_subscriptions(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        visibility = await _visibility(session, current)
        subscriptions = list((await session.execute(select(ByteAiSubscription).where(ByteAiSubscription.org_id == current.org_id))).scalars())
        seats = list((await session.execute(select(ByteAiSeat).where(ByteAiSeat.org_id == current.org_id))).scalars())
        now = datetime.now(UTC)
        active_by_subscription: dict[str, int] = defaultdict(int)
        unused_by_subscription: dict[str, int] = defaultdict(int)
        email_subscriptions: dict[str, set[str]] = defaultdict(set)
        for seat in seats:
            active_by_subscription[seat.subscription_id] += int(seat.status == "assigned")
            last = seat.last_activity_at
            if last is None or (last if last.tzinfo else last.replace(tzinfo=UTC)) < now - timedelta(days=30):
                unused_by_subscription[seat.subscription_id] += 1
            if seat.assignee_email:
                email_subscriptions[seat.assignee_email.lower()].add(seat.subscription_id)
        return {
            "subscriptions": [
                {
                    "id": row.id,
                    "vendor": row.vendor,
                    "product": row.product,
                    "unit_price": row.unit_price,
                    "currency": row.currency,
                    "purchased_seats": row.purchased_seats,
                    "assigned_seats": active_by_subscription[row.id],
                    "unused_seats": unused_by_subscription[row.id],
                    "status": row.status,
                    "renews_at": _serialize(row.renews_at),
                }
                for row in subscriptions
            ],
            "duplicate_assignees": sum(1 for ids in email_subscriptions.values() if len(ids) > 1),
            "identity_redacted": visibility["redact_identity"],
        }

    @app.get("/api/v1/analytics/reconciliation")
    async def analytics_reconciliation(
        days: int = Query(default=30, ge=1, le=366),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        if current.role not in {"owner", "admin", "billing"}:
            raise HTTPException(status_code=403, detail="BYTE_BILLING_ROLE_REQUIRED")
        start, _end = _period(days)
        events = list((await session.execute(select(ByteExternalCostEvent).where(ByteExternalCostEvent.org_id == current.org_id, ByteExternalCostEvent.occurred_at >= start))).scalars())
        invoices = list((await session.execute(select(ByteExternalInvoice).where(ByteExternalInvoice.org_id == current.org_id, ByteExternalInvoice.period_end >= start))).scalars())
        groups: dict[tuple[str, str, str], list[ByteExternalCostEvent]] = defaultdict(list)
        for row in events:
            groups[(row.vendor, row.occurred_at.date().isoformat(), row.request_external_id or row.model or row.service)].append(row)
        selected = [max(rows, key=lambda row: (row.source_priority, row.created_at)) for rows in groups.values()]
        uncovered = [
            row
            for row in selected
            if not any(
                invoice.vendor.casefold() == row.vendor.casefold()
                and _as_utc(invoice.period_start)
                <= _as_utc(row.occurred_at)
                <= _as_utc(invoice.period_end)
                for invoice in invoices
            )
        ]
        invoice_cost = sum(row.normalized_amount_usd for row in invoices)
        return {
            "reconciled_cost_usd": invoice_cost + sum(row.normalized_amount_usd for row in uncovered),
            "raw_cost_usd": sum(row.normalized_amount_usd for row in events),
            "deduplicated_rows": len(events) - len(uncovered),
            "invoice_cost_usd": invoice_cost,
            "shared_unallocated_usd": invoice_cost + sum(row.normalized_amount_usd for row in uncovered if not row.principal_id and row.granularity in {"workspace-day", "invoice-only"}),
            "priority": ["invoice", "provider_cost_api", "verified_pricing"],
            "unconverted_currencies": sorted(
                {row.source_currency for row in [*events, *invoices] if row.source_currency != "USD" and row.normalized_amount_usd == 0}
            ),
        }

    @app.get("/api/v1/connectors")
    async def list_connectors(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        rows = list((await session.execute(select(ByteExternalAccount).where(ByteExternalAccount.org_id == current.org_id).order_by(ByteExternalAccount.created_at.desc()))).scalars())
        return {
            "connectors": [_connector_out(row) for row in rows],
            "supported_providers": sorted(SUPPORTED_CONNECTORS),
            "supported_scopes": {
                provider: sorted(scopes)
                for provider, scopes in sorted(CONNECTOR_SCOPES.items())
            },
        }

    @app.post("/api/v1/connectors")
    async def create_connector(
        payload: ConnectorCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        provider = payload.provider.strip().lower()
        if provider not in SUPPORTED_CONNECTORS:
            raise HTTPException(status_code=400, detail="BYTE_CONNECTOR_PROVIDER_UNSUPPORTED")
        if payload.base_url:
            try:
                await validate_connector_url(provider, payload.base_url)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            scopes = normalize_connector_scopes(provider, payload.scopes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        row = ByteExternalAccount(
            id=str(uuid4()), org_id=current.org_id, provider=provider, name=payload.name.strip(), base_url=payload.base_url.strip(),
            secret_config=json.dumps(payload.secret, sort_keys=True), config_json=json.dumps(payload.config, sort_keys=True), scopes_json=json.dumps(scopes), created_by=current.id,
        )
        session.add(row)
        await session.commit()
        return _connector_out(row)

    @app.patch("/api/v1/connectors/{connector_id}")
    async def update_connector(
        connector_id: str,
        payload: ConnectorUpdate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        row = await session.get(ByteExternalAccount, connector_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_CONNECTOR_NOT_FOUND")
        if payload.name is not None:
            row.name = payload.name.strip()
        if payload.base_url is not None:
            if payload.base_url:
                try:
                    await validate_connector_url(row.provider, payload.base_url)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            row.base_url = payload.base_url
        if payload.secret is not None:
            row.secret_config = json.dumps(payload.secret, sort_keys=True)
        if payload.config is not None:
            row.config_json = json.dumps(payload.config, sort_keys=True)
        if payload.scopes is not None:
            try:
                row.scopes_json = json.dumps(
                    normalize_connector_scopes(row.provider, payload.scopes)
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if payload.enabled is not None:
            row.enabled = payload.enabled
        await session.commit()
        return _connector_out(row)

    @app.delete("/api/v1/connectors/{connector_id}")
    async def delete_connector(
        connector_id: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, bool]:
        row = await session.get(ByteExternalAccount, connector_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_CONNECTOR_NOT_FOUND")
        row.enabled = False
        row.secret_config = ""
        row.cursor_cipher = ""
        row.status = "disconnected"
        await session.commit()
        return {"deleted": True}

    @app.post("/api/v1/connectors/{connector_id}/test")
    async def test_connector_route(
        connector_id: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        row = await session.get(ByteExternalAccount, connector_id)
        if row is None or row.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_CONNECTOR_NOT_FOUND")
        try:
            result = await test_connector(row)
        except ValueError as exc:
            row.status = "error"
            row.last_error = str(exc)[:240]
            await session.commit()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        row.status = str(result["status"])
        row.last_error = ""
        await session.commit()
        return result

    @app.post("/api/v1/connectors/{connector_id}/sync")
    async def sync_connector_route(
        connector_id: str,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        row = await session.get(ByteExternalAccount, connector_id)
        if row is None or row.org_id != current.org_id or not row.enabled:
            raise HTTPException(status_code=404, detail="BYTE_CONNECTOR_NOT_FOUND")
        return _sync_out(await sync_connector(session, row))

    @app.post("/api/v1/connectors/{connector_id}/import")
    async def import_connector_route(
        connector_id: str,
        file: UploadFile = File(...),
        vendor: str = Form(default="Imported"),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        row = await session.get(ByteExternalAccount, connector_id)
        if row is None or row.org_id != current.org_id or row.provider not in {"csv", "focus", "invoice", "github_copilot"}:
            raise HTTPException(status_code=404, detail="BYTE_IMPORT_CONNECTOR_NOT_FOUND")
        content = await file.read(25 * 1024 * 1024 + 1)
        return _sync_out(await import_connector_events(session, row, content, vendor=vendor[:80]))

    @app.get("/api/v1/principals")
    async def list_principals(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        visibility = await _visibility(session, current)
        if visibility["aggregate_only"]:
            raise HTTPException(status_code=403, detail="BYTE_AGGREGATE_ONLY_ROLE")
        rows = list((await session.execute(select(BytePrincipal).where(BytePrincipal.org_id == current.org_id).order_by(BytePrincipal.display_name))).scalars())
        return {"principals": [{"id": _identity(row.id, visibility), "display_name": "Redacted" if visibility["redact_identity"] else row.display_name, "email": "" if visibility["redact_identity"] else row.email, "principal_type": row.principal_type, "active": row.active} for row in rows]}

    @app.post("/api/v1/principals")
    async def create_principal(
        payload: PrincipalCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        principal_type = payload.principal_type.strip().lower()
        if principal_type not in {"person", "service"}:
            raise HTTPException(status_code=400, detail="BYTE_PRINCIPAL_TYPE_INVALID")
        key = payload.principal_key.strip() or payload.email.strip().lower() or f"service:{uuid4()}"
        row = BytePrincipal(id=str(uuid4()), org_id=current.org_id, principal_key=key, principal_type=principal_type, display_name=payload.display_name.strip(), email=payload.email.strip().lower())
        session.add(row)
        await session.commit()
        return {"id": row.id, "display_name": row.display_name, "email": row.email, "principal_type": row.principal_type}

    @app.get("/api/v1/teams")
    async def list_teams(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        visibility = await _visibility(session, current)
        rows = list((await session.execute(select(ByteTeam).where(ByteTeam.org_id == current.org_id).order_by(ByteTeam.name))).scalars())
        if visibility["role"] == "manager":
            rows = [row for row in rows if row.id in visibility["team_ids"]]
        elif visibility["role"] == "member":
            membership_ids = set((await session.execute(select(ByteTeamMembership.team_id).where(ByteTeamMembership.org_id == current.org_id, ByteTeamMembership.principal_id == visibility["principal_id"]))).scalars())
            rows = [row for row in rows if row.id in membership_ids]
        return {"teams": [{"id": row.id, "name": row.name, "manager_principal_id": _identity(row.manager_principal_id, visibility), "active": row.active} for row in rows]}

    @app.post("/api/v1/teams")
    async def create_team(
        payload: TeamCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        if payload.manager_principal_id:
            manager = await session.get(BytePrincipal, payload.manager_principal_id)
            if manager is None or manager.org_id != current.org_id or not manager.active:
                raise HTTPException(status_code=400, detail="BYTE_TEAM_MANAGER_INVALID")
        row = ByteTeam(id=str(uuid4()), org_id=current.org_id, name=payload.name.strip(), manager_principal_id=payload.manager_principal_id)
        session.add(row)
        await session.commit()
        return {"id": row.id, "name": row.name, "manager_principal_id": row.manager_principal_id}

    @app.get("/api/v1/cost-centers")
    async def list_cost_centers(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        rows = list((await session.execute(select(ByteCostCenter).where(ByteCostCenter.org_id == current.org_id).order_by(ByteCostCenter.code))).scalars())
        return {"cost_centers": [{"id": row.id, "code": row.code, "name": row.name, "active": row.active} for row in rows]}

    @app.post("/api/v1/cost-centers")
    async def create_cost_center(
        payload: CostCenterCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        if payload.owner_principal_id:
            owner = await session.get(BytePrincipal, payload.owner_principal_id)
            if owner is None or owner.org_id != current.org_id or not owner.active:
                raise HTTPException(status_code=400, detail="BYTE_COST_CENTER_OWNER_INVALID")
        row = ByteCostCenter(id=str(uuid4()), org_id=current.org_id, code=payload.code.strip(), name=payload.name.strip(), owner_principal_id=payload.owner_principal_id)
        session.add(row)
        await session.commit()
        return {"id": row.id, "code": row.code, "name": row.name}

    @app.post("/api/v1/identity-links")
    async def create_identity_link(
        payload: IdentityLinkCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        principal = await session.get(BytePrincipal, payload.principal_id)
        if principal is None or principal.org_id != current.org_id:
            raise HTTPException(status_code=404, detail="BYTE_PRINCIPAL_NOT_FOUND")
        existing = (
            await session.execute(
                select(ByteIdentityLink).where(
                    ByteIdentityLink.org_id == current.org_id,
                    ByteIdentityLink.source == payload.source,
                    ByteIdentityLink.external_subject == payload.external_subject,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.principal_id != principal.id:
                raise HTTPException(status_code=409, detail="BYTE_IDENTITY_LINK_CONFLICT")
            return {
                "id": existing.id,
                "principal_id": existing.principal_id,
                "source": existing.source,
                "external_subject": existing.external_subject,
                "confidence": existing.confidence,
            }
        row = ByteIdentityLink(id=str(uuid4()), org_id=current.org_id, principal_id=principal.id, source=payload.source, external_subject=payload.external_subject, confidence=payload.confidence, attributes_json=json.dumps(payload.attributes, sort_keys=True))
        session.add(row)
        await session.commit()
        return {"id": row.id, "principal_id": row.principal_id, "source": row.source, "external_subject": row.external_subject, "confidence": row.confidence}

    @app.get("/api/v1/budgets")
    async def list_budgets(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        if current.role not in {"owner", "admin", "billing", "manager"}:
            raise HTTPException(status_code=403, detail="BYTE_BUDGET_ROLE_REQUIRED")
        rows = list((await session.execute(select(ByteBudget).where(ByteBudget.org_id == current.org_id))).scalars())
        if current.role == "manager":
            visible_teams = await _visible_team_ids(session, current) or set()
            rows = [
                row
                for row in rows
                if row.scope_type == "team" and row.scope_id in visible_teams
            ]
        utilization = await _evaluate_budgets(session, current.org_id, rows)
        alerts = list((await session.execute(select(ByteAlert).where(ByteAlert.org_id == current.org_id, ByteAlert.status == "open"))).scalars())
        return {
            "budgets": [
                {
                    "id": row.id,
                    "name": row.name,
                    "scope_type": row.scope_type,
                    "scope_id": row.scope_id,
                    "period": row.period,
                    "amount": row.amount,
                    "currency": row.currency,
                    "warning_threshold_pct": row.warning_threshold_pct,
                    "critical_threshold_pct": row.critical_threshold_pct,
                    "active": row.active,
                    **utilization.get(row.id, {}),
                }
                for row in rows
            ],
            "open_alerts": [
                {
                    "id": row.id,
                    "budget_id": row.budget_id,
                    "severity": row.severity,
                    "title": row.title,
                    "detail": _json(row.detail_json, {}),
                    "opened_at": _serialize(row.opened_at),
                }
                for row in alerts
                if current.role != "manager" or row.budget_id in utilization
            ],
        }

    @app.post("/api/v1/budgets")
    async def create_budget(
        payload: BudgetCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        if payload.critical_threshold_pct < payload.warning_threshold_pct:
            raise HTTPException(status_code=400, detail="BYTE_BUDGET_THRESHOLDS_INVALID")
        budget_values = payload.model_dump()
        budget_values["currency"] = str(payload.currency or "USD").upper()[:8]
        if budget_values["currency"] != "USD":
            raise HTTPException(
                status_code=400,
                detail="BYTE_BUDGET_CURRENCY_REQUIRES_VERIFIED_FX",
            )
        row = ByteBudget(id=str(uuid4()), org_id=current.org_id, **budget_values)
        session.add(row)
        await session.commit()
        utilization = await _evaluate_budgets(session, current.org_id, [row])
        return {"id": row.id, **budget_values, **utilization[row.id]}

    @app.get("/api/v1/optimizations/certifications")
    async def list_certifications(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        rows = list((await session.execute(select(ByteMethodCertification).where((ByteMethodCertification.org_id == current.org_id) | (ByteMethodCertification.org_id.is_(None))).order_by(ByteMethodCertification.updated_at.desc()))).scalars())
        return {"certifications": [{"id": row.id, "scope": row.scope_key, "provider_family": row.provider_family, "model_revision": row.model_revision, "native_surface": row.native_surface, "method_id": row.method_id, "method_version": row.method_version, "proof_class": row.proof_class, "activation_state": row.activation_state, "samples": row.latest_window_samples, "eligible_samples": row.eligible_samples, "cost_reduction_pct": row.cost_reduction_pct, "cost_reduction_lcb_pct": row.cost_reduction_lcb_pct, "ttft_delta_ucb_ms": row.ttft_delta_ucb_ms, "p50_delta_ucb_ms": row.p50_delta_ucb_ms, "p95_delta_ucb_ms": row.p95_delta_ucb_ms, "quality_regressions": row.direct_pass_byte_fail_count, "endpoint_mismatches": row.endpoint_mismatch_count, "failure_reason": row.last_failure_reason, "last_evaluated_at": _serialize(row.last_evaluated_at)} for row in rows]}

    @app.post("/api/v1/optimizations/calibration-jobs")
    async def create_calibration_job(
        payload: CalibrationCreate,
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        from .exact_optimization import METHOD_REGISTRY
        from .models import ByteEndpoint

        if payload.method_id not in METHOD_REGISTRY:
            raise HTTPException(status_code=400, detail="BYTE_OPTIMIZATION_METHOD_NOT_FOUND")
        spec = METHOD_REGISTRY[payload.method_id]
        if spec.proof_class == "algebraic_exact":
            raise HTTPException(status_code=400, detail="BYTE_CERTIFICATION_NOT_REQUIRED")
        if not payload.customer_funded:
            raise HTTPException(
                status_code=403,
                detail="BYTE_PLATFORM_CALIBRATION_INTERNAL_ONLY",
            )
        dimensions = dict(payload.dimensions)
        endpoint_id = int(dimensions.get("endpoint_id") or 0)
        endpoint = await session.get(ByteEndpoint, endpoint_id)
        if endpoint is None or endpoint.org_id != current.org_id:
            raise HTTPException(status_code=400, detail="BYTE_CUSTOMER_ENDPOINT_REQUIRED")
        if spec.proof_class in {"model_interpreted", "research"} and (
            float(dimensions.get("input_price_per_million") or 0.0) <= 0.0
            or float(dimensions.get("output_price_per_million") or 0.0) < 0.0
        ):
            raise HTTPException(status_code=400, detail="BYTE_CERTIFICATION_PRICING_REQUIRED")
        dimensions["samples_per_window"] = max(
            30, min(100, int(dimensions.get("samples_per_window") or 30))
        )
        row = ByteCalibrationJob(id=str(uuid4()), org_id=current.org_id, state="queued", method_id=payload.method_id, provider_family=payload.provider_family, model_revision=payload.model_revision, native_surface=payload.native_surface, capability_signature=payload.capability_signature, dimensions_json=json.dumps(dimensions, sort_keys=True), credential_env_name="", customer_funded=True)
        session.add(row)
        await session.commit()
        return {"id": row.id, "state": row.state}

    @app.get("/api/v1/optimizations/calibration-jobs")
    async def list_calibration_jobs(
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        rows = list((await session.execute(select(ByteCalibrationJob).where((ByteCalibrationJob.org_id == current.org_id) | (ByteCalibrationJob.org_id.is_(None))).order_by(ByteCalibrationJob.created_at.desc()).limit(100))).scalars())
        return {"jobs": [{"id": row.id, "state": row.state, "method_id": row.method_id, "provider_family": row.provider_family, "model_revision": row.model_revision, "native_surface": row.native_surface, "attempts": row.attempts, "last_error": row.last_error, "created_at": _serialize(row.created_at), "completed_at": _serialize(row.completed_at)} for row in rows]}

    @app.get("/api/v1/optimizations/slo")
    async def optimization_slo(
        days: int = Query(default=30, ge=1, le=30),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_user),
    ) -> dict[str, Any]:
        start, _end = _period(days)
        rows = list((await session.execute(select(ByteOptimizationPairedSample).where(ByteOptimizationPairedSample.org_id == current.org_id, ByteOptimizationPairedSample.created_at >= start).order_by(ByteOptimizationPairedSample.created_at.asc()).limit(100))).scalars())
        samples = [PairedMeasurement(direct_cost_usd=row.direct_cost_usd, byte_cost_usd=row.byte_cost_usd, direct_ttft_ms=row.direct_ttft_ms, byte_ttft_ms=row.byte_ttft_ms, direct_latency_ms=row.direct_latency_ms, byte_latency_ms=row.byte_latency_ms, direct_quality_passed=row.direct_quality_passed, byte_quality_passed=row.byte_quality_passed, endpoint_identity_match=row.endpoint_identity_match, usage_trusted=row.direct_usage_state == "trusted" and row.byte_usage_state == "trusted", eligible=row.eligible, created_at=row.created_at if row.created_at.tzinfo else row.created_at.replace(tzinfo=UTC)) for row in rows]
        evaluation = evaluate_portfolio_window(samples)
        return {
            **dataclasses.asdict(evaluation),
            "target_cost_reduction_lcb_pct": 25.0,
            "traffic_includes_no_opportunity": True,
        }

    @app.post("/api/v1/scim-tokens")
    async def create_scim_token(
        name: str = Query(min_length=1, max_length=160),
        session: AsyncSession = Depends(get_session),
        current: CurrentUser = Depends(require_admin),
    ) -> dict[str, Any]:
        raw = f"byte_scim_{secrets.token_urlsafe(32)}"
        row = ByteScimToken(id=str(uuid4()), org_id=current.org_id, token_hash=hashlib.sha256(raw.encode()).hexdigest(), name=name, created_by=current.id)
        session.add(row)
        await session.commit()
        return {"id": row.id, "name": row.name, "token": raw, "created_at": _serialize(row.created_at)}

    @app.get("/scim/v2/ServiceProviderConfig")
    async def scim_service_provider_config(org_id: int = Depends(_scim_org)) -> dict[str, Any]:
        _ = org_id
        return {"schemas": ["urn:ietf:params:scim:schemas:core:2.0:ServiceProviderConfig"], "patch": {"supported": True}, "bulk": {"supported": False, "maxOperations": 0, "maxPayloadSize": 0}, "filter": {"supported": True, "maxResults": 200}, "changePassword": {"supported": False}, "sort": {"supported": False}, "etag": {"supported": False}, "authenticationSchemes": [{"type": "oauthbearertoken", "name": "Bearer Token", "description": "Byte SCIM bearer token", "specUri": "https://www.rfc-editor.org/rfc/rfc6750", "primary": True}]}

    @app.get("/scim/v2/ResourceTypes")
    async def scim_resource_types(org_id: int = Depends(_scim_org)) -> dict[str, Any]:
        _ = org_id
        resources = [{"id": "User", "name": "User", "endpoint": "/Users", "schema": "urn:ietf:params:scim:schemas:core:2.0:User"}, {"id": "Group", "name": "Group", "endpoint": "/Groups", "schema": "urn:ietf:params:scim:schemas:core:2.0:Group"}]
        return {"schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"], "totalResults": len(resources), "startIndex": 1, "itemsPerPage": len(resources), "Resources": resources}

    @app.get("/scim/v2/Schemas")
    async def scim_schemas(org_id: int = Depends(_scim_org)) -> dict[str, Any]:
        _ = org_id
        resources = [{"id": "urn:ietf:params:scim:schemas:core:2.0:User", "name": "User", "attributes": []}, {"id": "urn:ietf:params:scim:schemas:core:2.0:Group", "name": "Group", "attributes": []}]
        return {"schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"], "totalResults": 2, "startIndex": 1, "itemsPerPage": 2, "Resources": resources}

    @app.get("/scim/v2/Users")
    async def scim_list_users(
        filter: str = "",
        startIndex: int = Query(default=1, ge=1),
        count: int = Query(default=100, ge=1, le=200),
        org_id: int = Depends(_scim_org),
        session: AsyncSession = Depends(get_session),
    ) -> dict[str, Any]:
        conditions = [
            BytePrincipal.org_id == org_id,
            BytePrincipal.principal_type == "person",
            BytePrincipal.scim_deleted_at.is_(None),
        ]
        match = re.fullmatch(r'\s*userName\s+eq\s+"([^"]+)"\s*', filter, flags=re.IGNORECASE) if filter else None
        if filter and not match:
            raise _scim_error(400, "Unsupported SCIM filter")
        if match:
            conditions.append(func.lower(BytePrincipal.email) == match.group(1).lower())
        query = select(BytePrincipal).where(*conditions)
        rows = list((await session.execute(query.order_by(BytePrincipal.created_at).offset(startIndex - 1).limit(count))).scalars())
        total = int((await session.execute(select(func.count(BytePrincipal.id)).where(*conditions))).scalar_one())
        return {"schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"], "totalResults": total, "startIndex": startIndex, "itemsPerPage": len(rows), "Resources": [_scim_user(row) for row in rows]}

    @app.post("/scim/v2/Users", status_code=201)
    async def scim_create_user(payload: dict[str, Any], org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        username = str(payload.get("userName") or "").strip().lower()
        if not username:
            raise _scim_error(400, "userName is required")
        existing = (await session.execute(select(BytePrincipal).where(BytePrincipal.org_id == org_id, func.lower(BytePrincipal.email) == username))).scalar_one_or_none()
        if existing is not None:
            raise _scim_error(409, "userName already exists")
        row = BytePrincipal(id=str(uuid4()), org_id=org_id, principal_key=str(payload.get("externalId") or username), principal_type="person", display_name=str(payload.get("displayName") or username), email=username, active=bool(payload.get("active", True)), metadata_json="{}")
        session.add(row)
        session.add(ByteIdentityLink(id=str(uuid4()), org_id=org_id, principal_id=row.id, source="scim", external_subject=str(payload.get("externalId") or username), confidence=1.0, attributes_json="{}"))
        await session.commit()
        await session.refresh(row)
        return _scim_user(row)

    @app.get("/scim/v2/Users/{user_id}")
    async def scim_get_user(user_id: str, org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(BytePrincipal, user_id)
        if row is None or row.org_id != org_id or row.scim_deleted_at is not None:
            raise _scim_error(404, "User not found")
        return _scim_user(row)

    @app.patch("/scim/v2/Users/{user_id}")
    async def scim_patch_user(user_id: str, payload: dict[str, Any], org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(BytePrincipal, user_id)
        if row is None or row.org_id != org_id or row.scim_deleted_at is not None:
            raise _scim_error(404, "User not found")
        for operation in payload.get("Operations") or []:
            if not isinstance(operation, dict) or str(operation.get("op") or "").lower() not in {"add", "replace", "remove"}:
                continue
            path = str(operation.get("path") or "").lower()
            value = operation.get("value")
            if path == "active":
                row.active = bool(value)
            elif path == "displayname":
                row.display_name = str(value)[:160]
            elif path == "" and isinstance(value, dict):
                if value.get("displayName") is not None:
                    row.display_name = str(value["displayName"])[:160]
                if value.get("active") is not None:
                    row.active = bool(value["active"])
        await session.commit()
        await session.refresh(row)
        return _scim_user(row)

    @app.delete("/scim/v2/Users/{user_id}", status_code=204)
    async def scim_delete_user(user_id: str, org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> None:
        row = await session.get(BytePrincipal, user_id)
        if row is None or row.org_id != org_id or row.scim_deleted_at is not None:
            raise _scim_error(404, "User not found")
        row.active = False
        row.scim_deleted_at = datetime.now(UTC)
        await session.commit()

    @app.get("/scim/v2/Groups")
    async def scim_list_groups(org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        rows = list((await session.execute(select(ByteTeam).where(ByteTeam.org_id == org_id, ByteTeam.active.is_(True)).order_by(ByteTeam.name))).scalars())
        resources = [await _scim_group(session, row) for row in rows]
        return {"schemas": ["urn:ietf:params:scim:api:messages:2.0:ListResponse"], "totalResults": len(resources), "startIndex": 1, "itemsPerPage": len(resources), "Resources": resources}

    @app.post("/scim/v2/Groups", status_code=201)
    async def scim_create_group(payload: dict[str, Any], org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        name = str(payload.get("displayName") or "").strip()
        if not name:
            raise _scim_error(400, "displayName is required")
        duplicate = (
            await session.execute(
                select(ByteTeam.id).where(
                    ByteTeam.org_id == org_id,
                    func.lower(ByteTeam.name) == name.lower(),
                )
            )
        ).scalar_one_or_none()
        if duplicate is not None:
            raise _scim_error(409, "displayName already exists")
        member_ids = await _scim_member_ids(
            session, org_id, payload.get("members") or []
        )
        row = ByteTeam(id=str(uuid4()), org_id=org_id, name=name, external_id=str(payload.get("externalId") or ""))
        session.add(row)
        await session.flush()
        for principal_id in member_ids:
            session.add(ByteTeamMembership(org_id=org_id, team_id=row.id, principal_id=principal_id))
        await session.commit()
        await session.refresh(row)
        return await _scim_group(session, row)

    @app.get("/scim/v2/Groups/{group_id}")
    async def scim_get_group(group_id: str, org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(ByteTeam, group_id)
        if row is None or row.org_id != org_id or not row.active:
            raise _scim_error(404, "Group not found")
        return await _scim_group(session, row)

    @app.patch("/scim/v2/Groups/{group_id}")
    async def scim_patch_group(group_id: str, payload: dict[str, Any], org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
        row = await session.get(ByteTeam, group_id)
        if row is None or row.org_id != org_id or not row.active:
            raise _scim_error(404, "Group not found")
        original_name = row.name
        for operation in payload.get("Operations") or []:
            if not isinstance(operation, dict):
                continue
            op_name = str(operation.get("op") or "").lower()
            path = str(operation.get("path") or "")
            value = operation.get("value")
            if path.lower() == "displayname" and op_name in {"add", "replace"}:
                row.name = str(value)[:160]
            elif path.lower().startswith("members"):
                members = value if isinstance(value, list) else []
                if op_name in {"add", "replace"}:
                    member_ids = await _scim_member_ids(session, org_id, members)
                    if op_name == "replace":
                        await session.execute(
                            delete(ByteTeamMembership).where(
                                ByteTeamMembership.team_id == row.id
                            )
                        )
                        existing: set[str] = set()
                    else:
                        existing = set((await session.execute(select(ByteTeamMembership.principal_id).where(ByteTeamMembership.team_id == row.id))).scalars())
                    for principal_id in member_ids:
                        if principal_id and principal_id not in existing:
                            session.add(ByteTeamMembership(org_id=org_id, team_id=row.id, principal_id=principal_id))
                elif op_name == "remove":
                    match = re.search(r'value\s+eq\s+"([^"]+)"', path, flags=re.IGNORECASE)
                    if match:
                        membership = (await session.execute(select(ByteTeamMembership).where(ByteTeamMembership.team_id == row.id, ByteTeamMembership.principal_id == match.group(1)))).scalar_one_or_none()
                        if membership is not None:
                            await session.delete(membership)
        if row.name != original_name:
            duplicate = (
                await session.execute(
                    select(ByteTeam.id).where(
                        ByteTeam.org_id == org_id,
                        func.lower(ByteTeam.name) == row.name.lower(),
                        ByteTeam.id != row.id,
                    )
                )
            ).scalar_one_or_none()
            if duplicate is not None:
                raise _scim_error(409, "displayName already exists")
        await session.commit()
        await session.refresh(row)
        return await _scim_group(session, row)

    @app.delete("/scim/v2/Groups/{group_id}", status_code=204)
    async def scim_delete_group(group_id: str, org_id: int = Depends(_scim_org), session: AsyncSession = Depends(get_session)) -> None:
        row = await session.get(ByteTeam, group_id)
        if row is None or row.org_id != org_id or not row.active:
            raise _scim_error(404, "Group not found")
        row.active = False
        await session.commit()
