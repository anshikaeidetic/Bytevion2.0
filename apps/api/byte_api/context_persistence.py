from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import threading
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from .content_identity import canonical_digest, canonical_json
from .db import SessionLocal
from .models import ByteContextNode, ByteContextSession, Organization

_REPLICA_LIMIT = 4096
_REPLICA_LOCK = threading.Lock()
_REPLICA: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _lineage(messages: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(canonical_digest(message) for message in messages)


def derive_context_session_id(
    *,
    explicit_session_id: str,
    org_id: int,
    endpoint_fingerprint: str,
    model_revision: str,
    messages: list[dict[str, Any]],
) -> str:
    if explicit_session_id.strip():
        return explicit_session_id.strip()[:128]
    lineage = _lineage(messages)
    best_session = ""
    best_prefix = 0
    with _REPLICA_LOCK:
        for session_id, entry in reversed(_REPLICA.items()):
            if (
                int(entry.get("org_id") or 0) != org_id
                or str(entry.get("endpoint_fingerprint") or "")
                != endpoint_fingerprint
                or str(entry.get("model_revision") or "") != model_revision
            ):
                continue
            previous = entry.get("lineage") or ()
            prefix = 0
            for left, right in zip(previous, lineage, strict=False):
                if left != right:
                    break
                prefix += 1
            if prefix > best_prefix:
                best_session = session_id
                best_prefix = prefix
    if best_session and best_prefix >= min(2, len(lineage)):
        return best_session
    return hashlib.sha256(
        canonical_json(
            {
                "org_id": org_id,
                "endpoint_fingerprint": endpoint_fingerprint,
                "model_revision": model_revision,
                "stable_prefix": lineage[:2],
            }
        ).encode("utf-8")
    ).hexdigest()[:32]


def register_context_lineage(
    *,
    session_id: str,
    org_id: int,
    endpoint_fingerprint: str,
    model_revision: str,
    messages: list[dict[str, Any]],
) -> None:
    with _REPLICA_LOCK:
        _REPLICA[session_id] = {
            "org_id": org_id,
            "endpoint_fingerprint": endpoint_fingerprint,
            "model_revision": model_revision,
            "lineage": _lineage(messages),
        }
        _REPLICA.move_to_end(session_id)
        while len(_REPLICA) > _REPLICA_LIMIT:
            _REPLICA.popitem(last=False)


async def _persist_context(
    *,
    session_id: str,
    org_id: int,
    endpoint_fingerprint: str,
    model_revision: str,
    native_surface: str,
    messages: list[dict[str, Any]],
) -> None:
    session_hash = canonical_digest({"org_id": org_id, "session_id": session_id})
    lineage = _lineage(messages)
    lineage_hash = canonical_digest(lineage)
    async with SessionLocal() as session:
        organization = await session.get(Organization, org_id)
        retain_raw = bool(
            organization is not None and organization.raw_content_retention
        )
        context = (
            await session.execute(
                select(ByteContextSession).where(
                    ByteContextSession.org_id == org_id,
                    ByteContextSession.session_hash == session_hash,
                )
            )
        ).scalar_one_or_none()
        if context is None:
            context = ByteContextSession(
                id=str(uuid4()),
                org_id=org_id,
                session_hash=session_hash,
                lineage_hash=lineage_hash,
                endpoint_fingerprint=endpoint_fingerprint,
                model_revision=model_revision,
                native_surface=native_surface,
            )
            session.add(context)
            await session.flush()
        parent_digest = ""
        checkpoints = 0
        for index, message in enumerate(messages):
            source_digest = lineage[index]
            node_type = (
                "checkpoint"
                if index % 20 == 0
                else f"turn:{str(message.get('role') or 'unknown')[:24]}"
            )
            node_digest = canonical_digest(
                {
                    "session": session_hash,
                    "index": index,
                    "source": source_digest,
                    "parent": parent_digest,
                    "node_type": node_type,
                }
            )
            exists = (
                await session.execute(
                    select(ByteContextNode.id).where(
                        ByteContextNode.org_id == org_id,
                        ByteContextNode.node_digest == node_digest,
                    )
                )
            ).scalar_one_or_none()
            if exists is None:
                session.add(
                    ByteContextNode(
                        org_id=org_id,
                        session_id=context.id,
                        node_digest=node_digest,
                        parent_digest=parent_digest,
                        node_type=node_type,
                        resource_key_hash=canonical_digest(
                            {
                                "role": message.get("role"),
                                "tool_call_id": message.get("tool_call_id"),
                            }
                        ),
                        source_digest=source_digest,
                        reconstructed_digest=source_digest,
                        payload_cipher=canonical_json(message) if retain_raw else "",
                        metadata_json=json.dumps(
                            {
                                "index": index,
                                "role": str(message.get("role") or ""),
                                "raw_retained": retain_raw,
                            },
                            sort_keys=True,
                        ),
                    )
                )
            parent_digest = node_digest
            checkpoints += int(node_type == "checkpoint")
        context.lineage_hash = lineage_hash
        context.last_node_digest = parent_digest
        context.checkpoint_count = checkpoints
        context.last_seen_at = datetime.now(UTC)
        await session.commit()


def schedule_context_persistence(**kwargs: Any) -> None:
    try:
        task = asyncio.create_task(_persist_context(**kwargs))
    except RuntimeError:
        return

    def consume(done: asyncio.Task[None]) -> None:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            done.result()

    task.add_done_callback(consume)
