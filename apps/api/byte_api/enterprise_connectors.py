from __future__ import annotations

import asyncio
import csv
import gzip
import hashlib
import io
import ipaddress
import json
import socket
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import (
    ByteAiSeat,
    ByteAiSubscription,
    ByteConnectorSyncRun,
    ByteExternalAccount,
    ByteExternalCostEvent,
    ByteExternalInvoice,
    BytePrincipal,
)

SUPPORTED_CONNECTORS = frozenset(
    {
        "openai",
        "anthropic",
        "google_cloud",
        "azure",
        "aws",
        "github_copilot",
        "focus",
        "csv",
        "invoice",
    }
)

CONNECTOR_SCOPES: dict[str, frozenset[str]] = {
    "openai": frozenset({"organization.usage.read", "organization.costs.read"}),
    "anthropic": frozenset({"usage.read", "cost.read"}),
    "google_cloud": frozenset({"cloud-billing.read", "vertex-usage.read"}),
    "azure": frozenset({"cost-management.read", "openai-logs.read"}),
    "aws": frozenset({"cur.read", "bedrock-logs.read"}),
    "github_copilot": frozenset({"copilot.metrics.read", "copilot.seats.read"}),
    "focus": frozenset({"import.read"}),
    "csv": frozenset({"import.read"}),
    "invoice": frozenset({"import.read"}),
}


def normalize_connector_scopes(provider: str, scopes: list[str]) -> list[str]:
    allowed = CONNECTOR_SCOPES.get(provider, frozenset())
    requested = {str(scope).strip().lower() for scope in scopes if str(scope).strip()}
    if requested - allowed:
        raise ValueError("BYTE_CONNECTOR_SCOPE_NOT_ALLOWED")
    return sorted(requested or allowed)

_ALLOWED_HOSTS = {
    "openai": {"api.openai.com"},
    "anthropic": {"api.anthropic.com"},
    "google_cloud": {"bigquery.googleapis.com", "cloudbilling.googleapis.com"},
    "azure": {"management.azure.com"},
    "github_copilot": {"api.github.com"},
}


def _json(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw or "")
    except (TypeError, ValueError):
        return fallback


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _datetime(value: Any, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, int | float):
        return datetime.fromtimestamp(float(value), UTC)
    if isinstance(value, str) and value.strip():
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except ValueError:
            pass
    return fallback


def _number(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _integer(value: Any) -> int:
    try:
        return max(0, int(float(value or 0)))
    except (TypeError, ValueError):
        return 0


def _public_address(hostname: str) -> bool:
    try:
        addresses = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not addresses:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


async def validate_connector_url(provider: str, url: str) -> str:
    parsed = urlsplit(url)
    hostname = str(parsed.hostname or "").lower()
    if parsed.scheme != "https" or not hostname or parsed.username or parsed.password:
        raise ValueError("BYTE_CONNECTOR_URL_INVALID")
    allowed = _ALLOWED_HOSTS.get(provider)
    if not allowed or hostname not in allowed:
        raise ValueError("BYTE_CONNECTOR_HOST_NOT_ALLOWED")
    if not await asyncio.to_thread(_public_address, hostname):
        raise ValueError("BYTE_CONNECTOR_HOST_UNREACHABLE")
    return url


@dataclass(frozen=True, slots=True)
class CanonicalCostEvent:
    source_event_id: str
    vendor: str
    service: str
    model: str
    tool: str
    principal_id: str
    team_id: str
    cost_center_id: str
    request_external_id: str
    granularity: str
    input_tokens: int
    output_tokens: int
    usage_quantity: float
    source_amount: float
    source_currency: str
    normalized_amount_usd: float
    attribution_confidence: float
    occurred_at: datetime
    source_priority: int
    source_payload_hash: str


@dataclass(frozen=True, slots=True)
class CanonicalInvoice:
    invoice_number: str
    vendor: str
    period_start: datetime
    period_end: datetime
    source_amount: float
    source_currency: str
    normalized_amount_usd: float
    status: str
    source_hash: str


def _secret(account: ByteExternalAccount) -> dict[str, Any]:
    value = _json(account.secret_config, {})
    if not isinstance(value, dict):
        raise ValueError("BYTE_CONNECTOR_SECRET_INVALID")
    return value


def _config(account: ByteExternalAccount) -> dict[str, Any]:
    value = _json(account.config_json, {})
    return value if isinstance(value, dict) else {}


async def _request_json(
    method: str,
    url: str,
    *,
    provider: str,
    headers: dict[str, str],
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
) -> Any:
    await validate_connector_url(provider, url)
    timeout = httpx.Timeout(30.0, connect=10.0)
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
    ) as client:
        for attempt in range(3):
            response = await client.request(
                method,
                url,
                headers=headers,
                params=params,
                json=payload,
            )
            if response.status_code == 429:
                if attempt >= 2:
                    raise ValueError("BYTE_CONNECTOR_RATE_LIMITED")
                try:
                    wait = min(5.0, max(0.1, float(response.headers.get("retry-after") or 1)))
                except ValueError:
                    wait = 1.0
                await asyncio.sleep(wait)
                continue
            if response.status_code >= 400:
                raise ValueError(f"BYTE_CONNECTOR_UPSTREAM_{response.status_code}")
            if response.status_code == 204:
                return {}
            try:
                return response.json()
            except ValueError as exc:
                raise ValueError("BYTE_CONNECTOR_RESPONSE_INVALID") from exc
    raise ValueError("BYTE_CONNECTOR_RATE_LIMITED")


def _bucket_results(payload: Any) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if not isinstance(payload, dict):
        return []
    buckets = payload.get("data")
    if not isinstance(buckets, list):
        buckets = payload.get("buckets")
    output: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for bucket in buckets if isinstance(buckets, list) else []:
        if not isinstance(bucket, dict):
            continue
        results = bucket.get("results")
        if not isinstance(results, list):
            results = bucket.get("data")
        if isinstance(results, list):
            output.extend(
                (bucket, result)
                for result in results
                if isinstance(result, dict)
            )
        else:
            output.append((bucket, bucket))
    return output


async def _openai_events(
    account: ByteExternalAccount,
    start: datetime,
    end: datetime,
) -> tuple[list[CanonicalCostEvent], str]:
    secret = _secret(account)
    token = str(secret.get("admin_key") or secret.get("api_key") or "")
    if not token:
        raise ValueError("BYTE_CONNECTOR_SECRET_REQUIRED")
    url = "https://api.openai.com/v1/organization/costs"
    params: dict[str, Any] = {
        "start_time": int(start.timestamp()),
        "end_time": int(end.timestamp()),
        "bucket_width": "1d",
        "limit": 31,
        "group_by": ["project_id", "line_item"],
    }
    events: list[CanonicalCostEvent] = []
    cursor = ""
    for _page in range(20):
        if cursor:
            params["page"] = cursor
        payload = await _request_json(
            "GET",
            url,
            provider="openai",
            headers={"Authorization": f"Bearer {token}"},
            params=params,
        )
        for bucket, result in _bucket_results(payload):
            amount = result.get("amount") if isinstance(result.get("amount"), dict) else {}
            occurred = _datetime(bucket.get("start_time"), start)
            source_id = _digest(
                {
                    "provider": "openai",
                    "bucket": bucket.get("start_time"),
                    "result": result,
                }
            )
            currency = str(amount.get("currency") or "usd").upper()
            source_amount = _number(amount.get("value"))
            events.append(
                CanonicalCostEvent(
                    source_event_id=source_id,
                    vendor="OpenAI",
                    service=str(result.get("line_item") or "API"),
                    model=str(result.get("model") or ""),
                    tool="",
                    principal_id="",
                    team_id="",
                    cost_center_id="",
                    request_external_id=str(result.get("api_key_id") or ""),
                    granularity="workspace-day",
                    input_tokens=0,
                    output_tokens=0,
                    usage_quantity=0.0,
                    source_amount=source_amount,
                    source_currency=currency,
                    normalized_amount_usd=source_amount if currency == "USD" else 0.0,
                    attribution_confidence=0.45,
                    occurred_at=occurred,
                    source_priority=2,
                    source_payload_hash=_digest(result),
                )
            )
        if not isinstance(payload, dict) or not payload.get("has_more"):
            cursor = ""
            break
        cursor = str(payload.get("next_page") or "")
        if not cursor:
            break
    return events, cursor


async def _anthropic_events(
    account: ByteExternalAccount,
    start: datetime,
    end: datetime,
) -> tuple[list[CanonicalCostEvent], str]:
    secret = _secret(account)
    token = str(secret.get("admin_key") or secret.get("api_key") or "")
    if not token:
        raise ValueError("BYTE_CONNECTOR_SECRET_REQUIRED")
    url = "https://api.anthropic.com/v1/organizations/cost_report"
    params: dict[str, Any] = {
        "starting_at": start.isoformat().replace("+00:00", "Z"),
        "ending_at": end.isoformat().replace("+00:00", "Z"),
        "bucket_width": "1d",
        "group_by[]": ["workspace_id", "description"],
        "limit": 31,
    }
    headers = {
        "x-api-key": token,
        "anthropic-version": "2023-06-01",
    }
    events: list[CanonicalCostEvent] = []
    cursor = ""
    for _page in range(20):
        if cursor:
            params["page"] = cursor
        payload = await _request_json(
            "GET",
            url,
            provider="anthropic",
            headers=headers,
            params=params,
        )
        for bucket, result in _bucket_results(payload):
            amount_value = (
                result.get("amount")
                or result.get("cost")
                or result.get("cost_usd")
                or 0
            )
            if isinstance(amount_value, dict):
                amount_value = amount_value.get("value") or amount_value.get("amount")
            # Anthropic's cost report uses decimal cents.
            source_amount = _number(amount_value) / 100.0
            occurred = _datetime(
                bucket.get("starting_at") or bucket.get("start_time"), start
            )
            events.append(
                CanonicalCostEvent(
                    source_event_id=_digest(
                        {
                            "provider": "anthropic",
                            "bucket": occurred.isoformat(),
                            "result": result,
                        }
                    ),
                    vendor="Anthropic",
                    service=str(result.get("description") or "Messages API"),
                    model=str(result.get("model") or ""),
                    tool="",
                    principal_id="",
                    team_id="",
                    cost_center_id="",
                    request_external_id=str(result.get("workspace_id") or ""),
                    granularity="workspace-day",
                    input_tokens=0,
                    output_tokens=0,
                    usage_quantity=0.0,
                    source_amount=source_amount,
                    source_currency="USD",
                    normalized_amount_usd=source_amount,
                    attribution_confidence=0.45,
                    occurred_at=occurred,
                    source_priority=2,
                    source_payload_hash=_digest(result),
                )
            )
        if not isinstance(payload, dict) or not payload.get("has_more"):
            cursor = ""
            break
        cursor = str(payload.get("next_page") or "")
        if not cursor:
            break
    return events, cursor


async def _github_events(
    account: ByteExternalAccount,
    start: datetime,
    end: datetime,
) -> tuple[list[CanonicalCostEvent], str]:
    secret = _secret(account)
    config = _config(account)
    token = str(secret.get("token") or "")
    org = str(config.get("organization") or "")
    if not token or not org:
        raise ValueError("BYTE_CONNECTOR_SECRET_REQUIRED")
    url = f"https://api.github.com/orgs/{org}/copilot/metrics/reports/users-28-day/latest"
    payload = await _request_json(
        "GET",
        url,
        provider="github_copilot",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2026-03-10",
        },
    )
    # Report download links expire quickly and may use a CDN host. They are intentionally not
    # followed by the connector; admins can import the signed NDJSON/CSV report through Byte.
    occurred = _datetime(
        payload.get("report_end_day") if isinstance(payload, dict) else None,
        end,
    )
    event = CanonicalCostEvent(
        source_event_id=_digest({"provider": "github_copilot", "payload": payload}),
        vendor="GitHub",
        service="Copilot",
        model="",
        tool="github-copilot",
        principal_id="",
        team_id="",
        cost_center_id="",
        request_external_id="",
        granularity="workspace-day",
        input_tokens=0,
        output_tokens=0,
        usage_quantity=0.0,
        source_amount=0.0,
        source_currency="USD",
        normalized_amount_usd=0.0,
        attribution_confidence=0.25,
        occurred_at=occurred,
        source_priority=2,
        source_payload_hash=_digest(payload),
    )
    return [event], ""


async def _github_seat_inventory(
    account: ByteExternalAccount,
) -> tuple[int, list[dict[str, Any]]]:
    secret = _secret(account)
    config = _config(account)
    token = str(secret.get("token") or "")
    org = str(config.get("organization") or "")
    if not token or not org:
        raise ValueError("BYTE_CONNECTOR_SECRET_REQUIRED")
    url = f"https://api.github.com/orgs/{org}/copilot/billing/seats"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2026-03-10",
    }
    records: list[dict[str, Any]] = []
    total = 0
    for page in range(1, 101):
        payload = await _request_json(
            "GET",
            url,
            provider="github_copilot",
            headers=headers,
            params={"per_page": 100, "page": page},
        )
        page_rows = payload.get("seats") if isinstance(payload, dict) else []
        if not isinstance(page_rows, list):
            raise ValueError("BYTE_CONNECTOR_RESPONSE_INVALID")
        total = max(total, _integer(payload.get("total_seats")))
        records.extend(row for row in page_rows if isinstance(row, dict))
        if len(page_rows) < 100:
            break
    return max(total, len(records)), records


async def _persist_github_seats(
    session: AsyncSession,
    account: ByteExternalAccount,
    purchased_seats: int,
    records: list[dict[str, Any]],
) -> tuple[int, int]:
    config = _config(account)
    organization = str(config.get("organization") or account.name)
    source_key = f"github_copilot:{organization.lower()}"
    subscription = (
        await session.execute(
            select(ByteAiSubscription).where(
                ByteAiSubscription.org_id == account.org_id,
                ByteAiSubscription.source_key == source_key,
            )
        )
    ).scalar_one_or_none()
    now = datetime.now(UTC)
    changed = 0
    if subscription is None:
        subscription = ByteAiSubscription(
            id=str(uuid4()),
            org_id=account.org_id,
            external_account_id=account.id,
            source_key=source_key,
            vendor="GitHub",
            product="Copilot",
        )
        session.add(subscription)
        await session.flush()
        changed += 1
    subscription.external_account_id = account.id
    subscription.unit_price = max(0.0, _number(config.get("unit_price")))
    subscription.currency = str(config.get("currency") or "USD").upper()[:8]
    subscription.purchased_seats = purchased_seats
    subscription.active_seats = len(records)
    subscription.status = "active"
    subscription.source_updated_at = now

    existing = {
        row.seat_key: row
        for row in (
            await session.execute(
                select(ByteAiSeat).where(
                    ByteAiSeat.subscription_id == subscription.id
                )
            )
        ).scalars()
    }
    principal_by_email = {
        row.email.lower(): row.id
        for row in (
            await session.execute(
                select(BytePrincipal).where(BytePrincipal.org_id == account.org_id)
            )
        ).scalars()
        if row.email
    }
    seen: set[str] = set()
    for record in records:
        assignee = record.get("assignee") if isinstance(record.get("assignee"), dict) else {}
        seat_key = str(
            assignee.get("id")
            or assignee.get("login")
            or record.get("id")
            or _digest(record)
        )[:240]
        seen.add(seat_key)
        email = str(assignee.get("email") or record.get("assignee_email") or "").lower()[:320]
        row = existing.get(seat_key)
        if row is None:
            row = ByteAiSeat(
                id=str(uuid4()),
                org_id=account.org_id,
                subscription_id=subscription.id,
                seat_key=seat_key,
            )
            session.add(row)
            changed += 1
        row.assignee_email = email
        row.principal_id = principal_by_email.get(email, "")
        row.status = (
            "pending_cancellation"
            if record.get("pending_cancellation_date")
            else "assigned"
        )
        row.last_activity_at = _datetime(record.get("last_activity_at"), now) if record.get("last_activity_at") else None
    revoked = 0
    for seat_key, row in existing.items():
        if seat_key not in seen and row.status != "revoked":
            row.status = "revoked"
            revoked += 1
            changed += 1
    return changed, revoked


async def _cloud_http_events(
    account: ByteExternalAccount,
    start: datetime,
    end: datetime,
) -> tuple[list[CanonicalCostEvent], str]:
    provider = account.provider
    secret = _secret(account)
    config = _config(account)
    token = str(secret.get("access_token") or "")
    endpoint = str(config.get("query_url") or account.base_url or "")
    if not token or not endpoint:
        raise ValueError("BYTE_CONNECTOR_SECRET_REQUIRED")
    await validate_connector_url(provider, endpoint)
    query = config.get("query") if isinstance(config.get("query"), dict) else {}
    payload = await _request_json(
        "POST" if query else "GET",
        endpoint,
        provider=provider,
        headers={"Authorization": f"Bearer {token}"},
        payload=query or None,
    )
    records = payload.get("rows") if isinstance(payload, dict) else []
    if not isinstance(records, list):
        records = payload.get("data") if isinstance(payload, dict) else []
    events = normalize_import_records(
        records if isinstance(records, list) else [],
        vendor="Google Cloud" if provider == "google_cloud" else "Microsoft Azure",
        default_time=start,
        source_priority=2,
        default_granularity="workspace-day",
    )
    return events, ""


def _aws_download(account: ByteExternalAccount) -> bytes:
    import botocore.session

    secret = _secret(account)
    config = _config(account)
    bucket = str(config.get("bucket") or "")
    prefix = str(config.get("prefix") or "")
    if not bucket:
        raise ValueError("BYTE_CONNECTOR_CONFIG_REQUIRED")
    session = botocore.session.get_session()
    client = session.create_client(
        "s3",
        region_name=str(config.get("region") or "us-east-1"),
        aws_access_key_id=str(secret.get("access_key_id") or "") or None,
        aws_secret_access_key=str(secret.get("secret_access_key") or "") or None,
        aws_session_token=str(secret.get("session_token") or "") or None,
    )
    keys: list[tuple[datetime, str]] = []
    continuation = ""
    for _page in range(20):
        params: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
        if continuation:
            params["ContinuationToken"] = continuation
        page = client.list_objects_v2(**params)
        for item in page.get("Contents") or []:
            key = str(item.get("Key") or "")
            if key.lower().endswith((".csv", ".csv.gz")):
                modified = item.get("LastModified")
                if not isinstance(modified, datetime):
                    modified = datetime.min.replace(tzinfo=UTC)
                keys.append((modified, key))
        if not page.get("IsTruncated"):
            break
        continuation = str(page.get("NextContinuationToken") or "")
        if not continuation:
            break
    if not keys:
        raise ValueError("BYTE_CONNECTOR_NO_CUR_FILES")
    selected = max(keys)[1]
    body = client.get_object(Bucket=bucket, Key=selected)["Body"].read()
    if selected.lower().endswith(".gz"):
        body = gzip.decompress(body)
    if len(body) > 100 * 1024 * 1024:
        raise ValueError("BYTE_IMPORT_TOO_LARGE")
    return body


async def _aws_events(
    account: ByteExternalAccount,
    start: datetime,
    end: datetime,
) -> tuple[list[CanonicalCostEvent], str]:
    body = await asyncio.to_thread(_aws_download, account)
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("BYTE_IMPORT_ENCODING_INVALID") from exc
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(csv.DictReader(io.StringIO(text, newline=""))):
        if index >= 500_000:
            raise ValueError("BYTE_IMPORT_ROW_LIMIT")
        occurred = row.get("lineItem/UsageStartDate") or row.get("usage_start_time")
        occurred_at = _datetime(occurred, start)
        if occurred_at < start or occurred_at > end:
            continue
        rows.append(
            {
                "id": row.get("identity/LineItemId") or row.get("line_item_id"),
                "vendor": "AWS",
                "service": row.get("product/ProductName")
                or row.get("lineItem/ProductCode")
                or "AWS",
                "model": row.get("resourceTags/user:Model")
                or row.get("lineItem/ResourceId")
                or "",
                "tool": "bedrock"
                if "bedrock" in str(row.get("lineItem/ProductCode") or "").lower()
                else "",
                "cost": row.get("lineItem/UnblendedCost")
                or row.get("lineItem/NetUnblendedCost")
                or 0,
                "currency": row.get("bill/BillingCurrency") or "USD",
                "usage_quantity": row.get("lineItem/UsageAmount") or 0,
                "occurred_at": occurred_at.isoformat(),
                "granularity": "workspace-day",
                "attribution_confidence": 0.4,
            }
        )
    return (
        normalize_import_records(
            rows,
            vendor="AWS",
            default_time=start,
            source_priority=2,
            default_granularity="workspace-day",
        ),
        "",
    )


def normalize_import_records(
    records: list[Any],
    *,
    vendor: str,
    default_time: datetime,
    source_priority: int,
    default_granularity: str,
) -> list[CanonicalCostEvent]:
    events: list[CanonicalCostEvent] = []
    for raw in records:
        if not isinstance(raw, dict):
            continue
        currency = str(raw.get("currency") or raw.get("source_currency") or "USD").upper()
        source_amount = _number(
            raw.get("cost")
            or raw.get("amount")
            or raw.get("source_amount")
        )
        source_id = str(raw.get("id") or raw.get("source_event_id") or "")
        if not source_id:
            source_id = _digest(raw)
        events.append(
            CanonicalCostEvent(
                source_event_id=source_id[:240],
                vendor=str(raw.get("vendor") or vendor)[:80],
                service=str(raw.get("service") or raw.get("product") or "")[:120],
                model=str(raw.get("model") or raw.get("model_id") or "")[:240],
                tool=str(raw.get("tool") or raw.get("application") or "")[:80],
                principal_id=str(raw.get("principal_id") or raw.get("user_id") or "")[:36],
                team_id=str(raw.get("team_id") or "")[:36],
                cost_center_id=str(raw.get("cost_center_id") or "")[:36],
                request_external_id=str(raw.get("request_id") or "")[:240],
                granularity=str(raw.get("granularity") or default_granularity)[:24],
                input_tokens=_integer(raw.get("input_tokens")),
                output_tokens=_integer(raw.get("output_tokens")),
                usage_quantity=_number(raw.get("usage_quantity") or raw.get("quantity")),
                source_amount=source_amount,
                source_currency=currency,
                normalized_amount_usd=(
                    _number(raw.get("normalized_amount_usd"))
                    if raw.get("normalized_amount_usd") is not None
                    else source_amount
                    if currency == "USD"
                    else 0.0
                ),
                attribution_confidence=min(
                    1.0,
                    max(0.0, _number(raw.get("attribution_confidence") or 0.0)),
                ),
                occurred_at=_datetime(
                    raw.get("occurred_at")
                    or raw.get("usage_start_time")
                    or raw.get("date"),
                    default_time,
                ),
                source_priority=source_priority,
                source_payload_hash=_digest(raw),
            )
        )
    return events


def parse_cost_csv(
    content: bytes,
    *,
    vendor: str,
    source_priority: int = 2,
) -> list[CanonicalCostEvent]:
    if len(content) > 25 * 1024 * 1024:
        raise ValueError("BYTE_IMPORT_TOO_LARGE")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("BYTE_IMPORT_ENCODING_INVALID") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or len(reader.fieldnames) > 200:
        raise ValueError("BYTE_IMPORT_HEADER_INVALID")
    records: list[dict[str, Any]] = []
    for index, row in enumerate(reader):
        if index >= 200_000:
            raise ValueError("BYTE_IMPORT_ROW_LIMIT")
        cleaned = {
            str(key or "").strip(): str(value or "").strip()
            for key, value in row.items()
        }
        records.append(cleaned)
    return normalize_import_records(
        records,
        vendor=vendor,
        default_time=datetime.now(UTC),
        source_priority=source_priority,
        default_granularity="invoice-only",
    )


def parse_invoice_csv(content: bytes, *, vendor: str) -> list[CanonicalInvoice]:
    if len(content) > 25 * 1024 * 1024:
        raise ValueError("BYTE_IMPORT_TOO_LARGE")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("BYTE_IMPORT_ENCODING_INVALID") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames or len(reader.fieldnames) > 200:
        raise ValueError("BYTE_IMPORT_HEADER_INVALID")
    now = datetime.now(UTC)
    invoices: list[CanonicalInvoice] = []
    for index, source_row in enumerate(reader):
        if index >= 200_000:
            raise ValueError("BYTE_IMPORT_ROW_LIMIT")
        row = {
            str(key or "").strip().lower(): str(value or "").strip()
            for key, value in source_row.items()
        }
        number = str(
            row.get("invoice_number")
            or row.get("invoice_id")
            or row.get("number")
            or row.get("id")
            or _digest(row)
        )[:160]
        period_start = _datetime(
            row.get("period_start")
            or row.get("billing_period_start")
            or row.get("start_date")
            or row.get("date"),
            now,
        )
        period_end = _datetime(
            row.get("period_end")
            or row.get("billing_period_end")
            or row.get("end_date")
            or row.get("date"),
            period_start,
        )
        if period_end < period_start:
            raise ValueError("BYTE_INVOICE_PERIOD_INVALID")
        currency = str(row.get("currency") or row.get("source_currency") or "USD").upper()[:8]
        amount = _number(
            row.get("total")
            or row.get("amount")
            or row.get("cost")
            or row.get("source_amount")
        )
        normalized = (
            _number(row.get("normalized_amount_usd"))
            if row.get("normalized_amount_usd") not in {None, ""}
            else amount
            if currency == "USD"
            else 0.0
        )
        status = str(row.get("status") or "open").lower()[:24]
        if status not in {"open", "paid", "closed", "credited", "void"}:
            status = "open"
        invoices.append(
            CanonicalInvoice(
                invoice_number=number,
                vendor=str(row.get("vendor") or vendor)[:80],
                period_start=period_start,
                period_end=period_end,
                source_amount=amount,
                source_currency=currency,
                normalized_amount_usd=normalized,
                status=status,
                source_hash=_digest(row),
            )
        )
    return invoices


def invoice_cost_events(invoices: list[CanonicalInvoice]) -> list[CanonicalCostEvent]:
    return [
        CanonicalCostEvent(
            source_event_id=f"invoice:{invoice.invoice_number}"[:240],
            vendor=invoice.vendor,
            service="invoice",
            model="",
            tool="",
            principal_id="",
            team_id="",
            cost_center_id="",
            request_external_id="",
            granularity="invoice-only",
            input_tokens=0,
            output_tokens=0,
            usage_quantity=1.0,
            source_amount=invoice.source_amount,
            source_currency=invoice.source_currency,
            normalized_amount_usd=invoice.normalized_amount_usd,
            attribution_confidence=1.0,
            occurred_at=invoice.period_end,
            source_priority=3,
            source_payload_hash=invoice.source_hash,
        )
        for invoice in invoices
    ]


async def _persist_events(
    session: AsyncSession,
    account: ByteExternalAccount,
    events: list[CanonicalCostEvent],
    *,
    update_existing: bool = False,
) -> tuple[int, int]:
    written = 0
    deduplicated = 0
    for event in events:
        exists = (
            await session.execute(
                select(ByteExternalCostEvent).where(
                    ByteExternalCostEvent.external_account_id == account.id,
                    ByteExternalCostEvent.source_event_id == event.source_event_id,
                )
            )
        ).scalar_one_or_none()
        if exists is not None:
            if update_existing and exists.source_payload_hash != event.source_payload_hash:
                for field, value in dataclass_dict(event).items():
                    setattr(exists, field, value)
                written += 1
                continue
            deduplicated += 1
            continue
        session.add(
            ByteExternalCostEvent(
                id=str(uuid4()),
                org_id=account.org_id,
                external_account_id=account.id,
                **dataclass_dict(event),
            )
        )
        written += 1
    return written, deduplicated


async def _persist_invoices(
    session: AsyncSession,
    account: ByteExternalAccount,
    invoices: list[CanonicalInvoice],
) -> tuple[int, int]:
    written = 0
    deduplicated = 0
    for invoice in invoices:
        existing = (
            await session.execute(
                select(ByteExternalInvoice).where(
                    ByteExternalInvoice.external_account_id == account.id,
                    ByteExternalInvoice.invoice_number == invoice.invoice_number,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.source_hash == invoice.source_hash:
                deduplicated += 1
                continue
            for field in CanonicalInvoice.__dataclass_fields__:
                setattr(existing, field, getattr(invoice, field))
            existing.received_at = datetime.now(UTC)
            written += 1
            continue
        session.add(
            ByteExternalInvoice(
                id=str(uuid4()),
                org_id=account.org_id,
                external_account_id=account.id,
                **{
                    field: getattr(invoice, field)
                    for field in CanonicalInvoice.__dataclass_fields__
                },
            )
        )
        written += 1
    return written, deduplicated


def dataclass_dict(event: CanonicalCostEvent) -> dict[str, Any]:
    return {
        field: getattr(event, field)
        for field in CanonicalCostEvent.__dataclass_fields__
    }


async def test_connector(account: ByteExternalAccount) -> dict[str, Any]:
    now = datetime.now(UTC)
    provider = account.provider
    if provider == "openai":
        events, _ = await _openai_events(account, now - timedelta(days=1), now)
    elif provider == "anthropic":
        events, _ = await _anthropic_events(account, now - timedelta(days=1), now)
    elif provider == "github_copilot":
        events, _ = await _github_events(account, now - timedelta(days=28), now)
    elif provider in {"google_cloud", "azure"}:
        events, _ = await _cloud_http_events(account, now - timedelta(days=1), now)
    elif provider == "aws":
        events, _ = await _aws_events(account, now - timedelta(days=1), now)
    elif provider in {"focus", "csv", "invoice"}:
        return {"status": "ready_for_import", "records": 0}
    else:
        raise ValueError("BYTE_CONNECTOR_PROVIDER_UNSUPPORTED")
    return {"status": "connected", "records": len(events)}


async def sync_connector(
    session: AsyncSession,
    account: ByteExternalAccount,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> ByteConnectorSyncRun:
    now = datetime.now(UTC)
    config = _config(account)
    end = end or now
    start = start or end - timedelta(days=max(1, min(31, int(config.get("lookback_days") or 7))))
    run = ByteConnectorSyncRun(
        id=str(uuid4()),
        org_id=account.org_id,
        external_account_id=account.id,
        status="running",
        cursor_before_hash=_digest(account.cursor_cipher) if account.cursor_cipher else "",
    )
    session.add(run)
    await session.flush()
    try:
        github_inventory: tuple[int, list[dict[str, Any]]] | None = None
        if account.provider == "openai":
            events, cursor = await _openai_events(account, start, end)
        elif account.provider == "anthropic":
            events, cursor = await _anthropic_events(account, start, end)
        elif account.provider == "github_copilot":
            events, cursor = await _github_events(account, start, end)
            github_inventory = await _github_seat_inventory(account)
        elif account.provider in {"google_cloud", "azure"}:
            events, cursor = await _cloud_http_events(account, start, end)
        elif account.provider == "aws":
            events, cursor = await _aws_events(account, start, end)
        else:
            raise ValueError("BYTE_CONNECTOR_REQUIRES_IMPORT")
        written, deduplicated = await _persist_events(session, account, events)
        seat_changes = 0
        seat_rows = 0
        if github_inventory is not None:
            seat_rows, seat_records = github_inventory
            seat_changes, _revoked = await _persist_github_seats(
                session, account, seat_rows, seat_records
            )
        account.cursor_cipher = cursor
        account.last_sync_at = now
        account.last_error = ""
        account.status = "connected"
        run.status = "completed"
        run.rows_read = len(events) + seat_rows
        run.rows_written = written + seat_changes
        run.rows_deduplicated = deduplicated
        run.cursor_after_hash = _digest(cursor) if cursor else ""
    except Exception as exc:
        account.last_error = str(exc)[:240]
        account.status = "error"
        run.status = "failed"
        run.error_code = (
            str(exc) if str(exc).startswith("BYTE_") else "BYTE_CONNECTOR_SYNC_FAILED"
        )[:80]
        run.error_detail = str(exc)[:240]
    run.completed_at = datetime.now(UTC)
    await session.commit()
    return run


async def import_connector_events(
    session: AsyncSession,
    account: ByteExternalAccount,
    content: bytes,
    *,
    vendor: str,
) -> ByteConnectorSyncRun:
    run = ByteConnectorSyncRun(
        id=str(uuid4()),
        org_id=account.org_id,
        external_account_id=account.id,
        status="running",
    )
    session.add(run)
    await session.flush()
    try:
        if account.provider == "invoice":
            invoices = parse_invoice_csv(content, vendor=vendor)
            events = invoice_cost_events(invoices)
            written, deduplicated = await _persist_invoices(
                session, account, invoices
            )
            await _persist_events(
                session,
                account,
                events,
                update_existing=True,
            )
        else:
            events = parse_cost_csv(content, vendor=vendor)
            written, deduplicated = await _persist_events(session, account, events)
        run.status = "completed"
        run.rows_read = len(events)
        run.rows_written = written
        run.rows_deduplicated = deduplicated
        account.status = "connected"
        account.last_sync_at = datetime.now(UTC)
        account.last_error = ""
    except Exception as exc:
        run.status = "failed"
        run.error_code = (
            str(exc) if str(exc).startswith("BYTE_") else "BYTE_CONNECTOR_IMPORT_FAILED"
        )[:80]
        run.error_detail = str(exc)[:240]
        account.status = "error"
        account.last_error = str(exc)[:240]
    run.completed_at = datetime.now(UTC)
    await session.commit()
    return run
