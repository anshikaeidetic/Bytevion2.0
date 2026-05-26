"""Apply per-org media pipeline overrides from a startup env var.

`BYTE_MEDIA_OVERRIDE_BOOTSTRAP` is a JSON list of entries that target an
org by `email` (owner) or `org_id` and set `media_pipeline_override` to
one of {`unset`, `on`, `off`}. Runs once during FastAPI lifespan startup.
Idempotent: writes only when the current value differs. Logs every action
to stdout (captured by CloudWatch) so the activation is auditable.

Example:
    BYTE_MEDIA_OVERRIDE_BOOTSTRAP='[{"email":"owner@example.com","override":"on"}]'
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import ByteUser, Organization

_LOG = logging.getLogger("byte.media_bootstrap")
_ALLOWED = {"unset", "on", "off"}


def _parse_entries(raw: str) -> list[dict[str, Any]]:
    if not raw or not raw.strip():
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        _LOG.warning("byte_media_bootstrap: invalid JSON, skipping (%s)", exc)
        return []
    if not isinstance(data, list):
        _LOG.warning("byte_media_bootstrap: expected a JSON list, got %s", type(data).__name__)
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        override = str(item.get("override") or "").strip().lower()
        if override not in _ALLOWED:
            _LOG.warning("byte_media_bootstrap: skip entry with invalid override=%r", override)
            continue
        if item.get("email"):
            out.append({"email": str(item["email"]).strip().lower(), "override": override})
        elif item.get("org_id"):
            try:
                out.append({"org_id": int(item["org_id"]), "override": override})
            except (TypeError, ValueError):
                _LOG.warning("byte_media_bootstrap: skip entry with non-int org_id=%r", item.get("org_id"))
        else:
            _LOG.warning("byte_media_bootstrap: skip entry missing email/org_id: %s", item)
    return out


async def _resolve_org(session: AsyncSession, entry: dict[str, Any]) -> Organization | None:
    if "org_id" in entry:
        return await session.get(Organization, int(entry["org_id"]))
    email = entry.get("email")
    if not email:
        return None
    result = await session.execute(select(ByteUser).where(ByteUser.email == email))
    user = result.scalar_one_or_none()
    if user is None:
        _LOG.info("byte_media_bootstrap: no user found for email=%s", email)
        return None
    return await session.get(Organization, int(user.org_id))


async def apply_overrides_from_env(session: AsyncSession, *, env_value: str | None = None) -> list[dict[str, Any]]:
    raw = env_value if env_value is not None else os.getenv("BYTE_MEDIA_OVERRIDE_BOOTSTRAP", "")
    entries = _parse_entries(raw)
    actions: list[dict[str, Any]] = []
    if not entries:
        return actions

    for entry in entries:
        target = entry.get("email") or f"org_id={entry.get('org_id')}"
        org = await _resolve_org(session, entry)
        if org is None:
            actions.append({"target": target, "status": "not_found"})
            continue
        current = (org.media_pipeline_override or "unset").strip().lower()
        desired = entry["override"]
        if current == desired:
            actions.append({"target": target, "org_id": int(org.id), "status": "unchanged", "override": current})
            continue
        org.media_pipeline_override = desired
        actions.append({"target": target, "org_id": int(org.id), "status": "updated", "from": current, "to": desired})

    if any(action["status"] == "updated" for action in actions):
        await session.commit()

    # Print to stdout for guaranteed CloudWatch visibility — Python root logger
    # defaults to WARNING and Uvicorn doesn't configure third-party loggers,
    # so `_LOG.info` calls disappear in containerized deploys. The bootstrap
    # is the only place we actively mutate org config at startup; surfacing
    # every action is the auditability promise.
    for action in actions:
        print(f"byte_media_bootstrap: {json.dumps(action, sort_keys=True)}", flush=True)
        _LOG.warning("byte_media_bootstrap: %s", action)
    return actions


def describe(actions: Iterable[dict[str, Any]]) -> str:
    return ", ".join(json.dumps(action, sort_keys=True) for action in actions)
