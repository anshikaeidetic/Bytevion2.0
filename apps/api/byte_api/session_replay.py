from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .byte_utils import approx_tokens, canonical_text, normalize_quality_gate_state
from .cache_reuse import lookup_route_response_cache
from .models import ByteChatMessage, ByteChatSession

QUALITY_CACHE_STATES = {"quality_held", "quality_improved", "passed_basic", "passed_verification"}


def _message_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return ""


def _canonical(value: str) -> str:
    # Shared canonical key (byte-identical to the old local body, hashes unchanged).
    return canonical_text(value)


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for item in reversed(messages):
        if str(item.get("role") or "") == "user":
            return _message_text(item).strip()
    return ""


def _request_prompt(request: Any) -> str:
    return "\n".join(str(getattr(message, "content", "") or "") for message in getattr(request, "messages", []) if getattr(message, "role", "") == "user").strip()


def _attachment_identity(request: Any) -> str:
    """A9: the attachment-set identity riding on the request (expansion stamp, else a
    deterministic hash of the sorted ids). Empty for attachment-less requests."""
    ids = [str(item) for item in (getattr(request, "attachment_ids", None) or []) if str(item)]
    if not ids:
        return ""
    stamped = str((getattr(request, "metadata", None) or {}).get("byte_attachment_identity") or "")
    if stamped:
        return stamped
    import hashlib

    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _replay_content(messages: list[dict[str, Any]]) -> str:
    current_index = next((index for index in range(len(messages) - 1, -1, -1) if str(messages[index].get("role") or "") == "user"), -1)
    if current_index <= 1:
        return ""
    current_key = _canonical(_message_text(messages[current_index]))
    if len(current_key) < 24:
        return ""
    for index in range(current_index - 1, -1, -1):
        if str(messages[index].get("role") or "") != "user" or _canonical(_message_text(messages[index])) != current_key:
            continue
        if index + 1 < current_index and str(messages[index + 1].get("role") or "") == "assistant" and not any(str(item.get("role") or "") == "user" for item in messages[index + 2 : current_index]):
            return _message_text(messages[index + 1]).strip()
    return ""


async def _assistant_for_content(session: AsyncSession, org_id: int, session_id: str, content: str) -> ByteChatMessage | None:
    # Content is encrypted at rest with a non-deterministic cipher, so a SQL `content == ?`
    # match never fires. Scan the session's recent assistant turns and compare the decrypted
    # value in Python (a single session holds few turns, so this stays cheap).
    # Org ownership is enforced via the session-row join: the caller-supplied session_id is
    # client-controlled metadata, so without the join a foreign org's session could steer this
    # org's replay/skip decisions.
    result = await session.execute(
        select(ByteChatMessage)
        .join(ByteChatSession, ByteChatSession.id == ByteChatMessage.session_id)
        .where(ByteChatSession.org_id == int(org_id))
        .where(ByteChatMessage.session_id == session_id)
        .where(ByteChatMessage.role == "assistant")
        .order_by(ByteChatMessage.created_at.desc(), ByteChatMessage.id.desc())
        .limit(50)
    )
    return next((row for row in result.scalars() if row.content == content), None)


def _assistant_metrics(assistant: ByteChatMessage) -> dict[str, Any]:
    try:
        metrics = json.loads(assistant.byte_metrics_json or "{}")
    except json.JSONDecodeError:
        metrics = {}
    return metrics if isinstance(metrics, dict) else {}


def _metrics_reusable(metrics: dict[str, Any], assistant: ByteChatMessage, alias_name: str) -> bool:
    quality_state = normalize_quality_gate_state(str(metrics.get("quality_gate_state") or metrics.get("quality_guard_state") or "quality_held"))
    prior_alias = str(metrics.get("selected_alias") or metrics.get("byte_alias") or assistant.model_used or "")
    return str(metrics.get("status") or "ok") != "error" and quality_state in QUALITY_CACHE_STATES and (not prior_alias or prior_alias == alias_name)


# P2-4 (D17): asking the SAME thing again is often the point — the user wants a fresh
# take. Any of these in the new turn forbids a verbatim replay of the old answer.
_RETRY_RE = re.compile(
    r"\b(?:again|retry|redo|regenerate|rephrase|another (?:one|version|take|answer)|one more|try (?:it )?again|different (?:answer|version|way))\b",
    re.IGNORECASE,
)
# Sampling temperature at or below this is effectively deterministic intent; above it
# (or unset — provider defaults are ~0.7-1.0) the caller expects fresh sampling, and a
# verbatim replay would misrepresent a regeneration.
_REPLAY_TEMPERATURE_CEILING = 0.35


async def _lookup_session_turn_replay(
    session: AsyncSession,
    *,
    org_id: int,
    alias_name: str,
    request: Any,
    messages: list[dict[str, Any]],
    prompt_tokens: int,
    intent_class: str = "",
) -> dict[str, Any] | None:
    session_id = str((getattr(request, "metadata", None) or {}).get("session_id") or "").strip()
    # A9: the replay key is effectively (canonical user text, attachment identity).
    # Prior turns' attachment sets are not persisted, so an attachment-carrying request
    # can never prove the earlier identical sentence was asked over the SAME document --
    # replaying would serve the OLD document's answer ("Tell me about this in pointers."
    # over the term sheet replayed the resume). No identity match -> no replay.
    if _attachment_identity(request):
        return None
    # P2-4 (D17): creative work is sampled, not looked up.
    if intent_class == "creative":
        return None
    temperature = getattr(request, "temperature", None)
    if temperature is None or float(temperature or 0.0) > _REPLAY_TEMPERATURE_CEILING:
        return None
    current_text = _last_user_text(messages) or _request_prompt(request)
    if _RETRY_RE.search(current_text):
        return None
    current_key = _canonical(current_text)
    content = _replay_content(messages)
    if not session_id or len(current_key) < 24 or not content:
        return None
    assistant = await _assistant_for_content(session, org_id, session_id, content)
    if assistant is None:
        return None
    metrics = _assistant_metrics(assistant)
    if not _metrics_reusable(metrics, assistant, alias_name):
        return None
    return {
        "kind": "session_exact",
        "reason": "same-session exact turn replay",
        "content": content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": int(metrics.get("tokens_out") or assistant.tokens_out or approx_tokens(content)),
        "similarity": 1.0,
        "semantic_risk_state": "safe_exact",
    }


async def lookup_response_shortcut(
    session: AsyncSession,
    *,
    org_id: int,
    prompt_hash: str,
    current_alias: str,
    requested_model: str,
    routing_status: str,
    multi_model: bool,
    request: Any,
    messages: list[dict[str, Any]],
    prompt_tokens: int,
    intent_class: str = "",
) -> dict[str, Any] | None:
    route_hit = await lookup_route_response_cache(session, org_id=org_id, prompt_hash=prompt_hash, current_alias=current_alias, requested_model=requested_model, routing_status=routing_status, multi_model=multi_model, default={})
    if route_hit.get("status") == "hit":
        return {**route_hit, "semantic_risk_state": "safe_route_exact"}
    replay = await _lookup_session_turn_replay(session, org_id=org_id, alias_name=current_alias, request=request, messages=messages, prompt_tokens=prompt_tokens, intent_class=intent_class)
    return {**replay, "status": "hit"} if replay is not None else None
