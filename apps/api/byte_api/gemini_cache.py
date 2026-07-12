from __future__ import annotations

import asyncio
import contextlib
import copy
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from sqlalchemy import select

from .content_identity import canonical_digest
from .db import SessionLocal
from .models import ByteAssetReference

_MEDIA_TYPE = "application/x-byte-gemini-cached-content"
_TTL_SECONDS = 300
_CACHE: dict[str, GeminiCacheHandle] = {}
_TASKS: dict[str, asyncio.Task[None]] = {}


@dataclass(frozen=True, slots=True)
class GeminiCacheHandle:
    key: str
    name: str
    expires_at: float


def _system_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    prefix: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict) or str(message.get("role") or "") not in {
            "system",
            "developer",
        }:
            break
        prefix.append(copy.deepcopy(message))
    return prefix


def cache_descriptor(payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    system = _system_messages(payload)
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
    key = canonical_digest(
        {
            "org": int(payload.get("byte_org_id") or 0),
            "provider_account": str(payload.get("byte_provider_account_id") or ""),
            "model": str(payload.get("model_ref") or ""),
            "surface": "generateContent",
            "system": system,
            "tools": tools,
        }
    )
    return key, system


def cached_content_for_payload(payload: dict[str, Any]) -> GeminiCacheHandle | None:
    key, _system = cache_descriptor(payload)
    handle = _CACHE.get(key)
    if handle is None or handle.expires_at <= time.time() + 10:
        _CACHE.pop(key, None)
        return None
    return handle


def _cache_url(endpoint_url: str, secret: str) -> str:
    parsed = urlsplit(str(endpoint_url or "").strip())
    path = parsed.path.rstrip("/")
    if "/models/" in path:
        path = path.split("/models/", 1)[0]
    if not path:
        path = "/v1beta"
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            f"{path}/cachedContents",
            f"key={quote(secret, safe='')}",
            "",
        )
    )


def _create_body(payload: dict[str, Any], system: list[dict[str, Any]]) -> dict[str, Any]:
    model = str(payload.get("model_ref") or "")
    model = model if model.startswith("models/") else f"models/{model}"
    system_text = "\n\n".join(
        str(message.get("content") or "") for message in system
    )
    body: dict[str, Any] = {
        "model": model,
        "displayName": f"Byte-{cache_descriptor(payload)[0][:24]}",
        "ttl": f"{_TTL_SECONDS}s",
    }
    if system_text:
        body["systemInstruction"] = {"parts": [{"text": system_text}]}
    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if not function.get("name"):
            continue
        declarations.append(
            {
                "name": str(function["name"]),
                "description": str(function.get("description") or ""),
                "parameters": function.get("parameters")
                if isinstance(function.get("parameters"), dict)
                else {"type": "object", "properties": {}},
            }
        )
    if declarations:
        body["tools"] = [{"functionDeclarations": declarations}]
    return body


async def ensure_cached_content(
    payload: dict[str, Any], *, timeout_seconds: float = 20.0
) -> GeminiCacheHandle | None:
    existing = cached_content_for_payload(payload)
    if existing is not None:
        return existing
    key, system = cache_descriptor(payload)
    body = _create_body(payload, system)
    if "systemInstruction" not in body and "tools" not in body:
        return None
    url = _cache_url(str(payload.get("endpoint_url") or ""), str(payload.get("secret_key") or ""))
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds, connect=min(10.0, timeout_seconds)),
        follow_redirects=False,
    ) as client:
        response = await client.post(url, json=body, headers={"content-type": "application/json"})
    if response.status_code >= 400:
        return None
    try:
        result = response.json()
    except ValueError:
        return None
    name = str(result.get("name") or "") if isinstance(result, dict) else ""
    if not name:
        return None
    handle = GeminiCacheHandle(key=key, name=name, expires_at=time.time() + _TTL_SECONDS)
    _CACHE[key] = handle
    await _persist_handle(payload, handle)
    return handle


async def _persist_handle(payload: dict[str, Any], handle: GeminiCacheHandle) -> None:
    org_id = int(payload.get("byte_org_id") or 0)
    if org_id <= 0:
        return
    endpoint_fingerprint = canonical_digest(
        {
            "org": org_id,
            "provider_account": str(payload.get("byte_provider_account_id") or ""),
        }
    )
    async with SessionLocal() as session:
        row = (
            await session.execute(
                select(ByteAssetReference).where(
                    ByteAssetReference.org_id == org_id,
                    ByteAssetReference.endpoint_fingerprint == endpoint_fingerprint,
                    ByteAssetReference.model_revision == str(payload.get("model_ref") or ""),
                    ByteAssetReference.content_hash == handle.key,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            row = ByteAssetReference(
                id=str(uuid4()),
                org_id=org_id,
                endpoint_fingerprint=endpoint_fingerprint,
                model_revision=str(payload.get("model_ref") or ""),
                content_hash=handle.key,
                media_type=_MEDIA_TYPE,
            )
            session.add(row)
        row.provider_handle_cipher = handle.name
        row.reference_count = int(row.reference_count or 0) + 1
        row.expires_at = datetime.now(UTC) + timedelta(seconds=_TTL_SECONDS)
        row.last_used_at = datetime.now(UTC)
        await session.commit()


def schedule_cached_content(payload: dict[str, Any]) -> None:
    key, _system = cache_descriptor(payload)
    if cached_content_for_payload(payload) is not None or key in _TASKS:
        return
    safe_payload = copy.deepcopy(payload)
    try:
        task = asyncio.create_task(_prime(key, safe_payload))
    except RuntimeError:
        return
    _TASKS[key] = task

    def consume(done: asyncio.Task[None]) -> None:
        _TASKS.pop(key, None)
        with contextlib.suppress(asyncio.CancelledError, Exception):
            done.result()

    task.add_done_callback(consume)


async def _prime(key: str, payload: dict[str, Any]) -> None:
    _ = key
    await ensure_cached_content(payload)


async def warm_cached_content_handles() -> int:
    now = datetime.now(UTC)
    async with SessionLocal() as session:
        rows = list(
            (
                await session.execute(
                    select(ByteAssetReference).where(
                        ByteAssetReference.media_type == _MEDIA_TYPE,
                        ByteAssetReference.expires_at.is_not(None),
                        ByteAssetReference.expires_at > now,
                    )
                )
            ).scalars()
        )
    loaded = 0
    for row in rows:
        expires = row.expires_at
        if expires is None:
            continue
        expires = expires if expires.tzinfo else expires.replace(tzinfo=UTC)
        name = str(row.provider_handle_cipher or "")
        if not name:
            continue
        _CACHE[row.content_hash] = GeminiCacheHandle(
            key=row.content_hash,
            name=name,
            expires_at=expires.timestamp(),
        )
        loaded += 1
    return loaded


def reset_cached_content_handles() -> None:
    _CACHE.clear()
    for task in list(_TASKS.values()):
        task.cancel()
    _TASKS.clear()


async def shutdown_cached_content_tasks() -> None:
    tasks = list(_TASKS.values())
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _TASKS.clear()
    _CACHE.clear()
