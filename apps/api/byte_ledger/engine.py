"""Byte Computation Ledger engine — content-addressed memoization of verified WORK, org-wide, EXACT tier only."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

_FINGERPRINT_LEN = 32
_PROVENANCE_HEAD = 12
_CLEAN_FINISH = {"stop", "end_turn", ""}
_FIELD_SEPARATOR = "\x1f"
_INPUT_SEPARATOR = "\x1e"
_INTENT_FIELD = "intent"
_INPUTS_FIELD = "inputs"
_MODEL_FIELD = "model"
_ORG_FIELD = "org"
_HOUR_SECONDS = 3600.0
_DAY_SECONDS = 86400.0


@dataclass(frozen=True)
class WorkClaim:
    intent: str
    inputs: tuple[str, ...]
    servable: bool


@dataclass(frozen=True)
class LedgerEntry:
    fingerprint: str
    content: str
    completion_tokens: int
    stored_at_epoch: float
    hits: int


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(item.get("text") or "") for item in value if isinstance(item, dict))
    return str(value or "")


def _normalize(value: str) -> str:
    return " ".join(str(value or "").split()).lower()


def _field(name: str, payload: str) -> str:
    return f"{name}{_FIELD_SEPARATOR}{payload}"


def work_fingerprint(*, task_intent: str, inputs: list[str], model_ref: str, org_id: int = 0) -> str:
    # org_id is a FIRST-CLASS field of the fingerprint so the tenant boundary is in the key itself,
    # not in caller partitioning — one org can never match another org's stored work. The store is
    # shadow-only today (services._apply_computation_ledger never serves), so the default 0 keeps the
    # current shadow fingerprints stable; the serve path must pass the real org_id before it goes live.
    intent = _normalize(task_intent)
    normalized_inputs = sorted(_normalize(item) for item in (inputs or []) if _normalize(item))
    if not intent or not normalized_inputs:
        return ""
    canonical = _FIELD_SEPARATOR.join(
        (
            _field(_ORG_FIELD, str(int(org_id))),
            _field(_INTENT_FIELD, intent),
            _field(_INPUTS_FIELD, _INPUT_SEPARATOR.join(normalized_inputs)),
            _field(_MODEL_FIELD, str(model_ref or "")),
        )
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:_FINGERPRINT_LEN]


def extract_work(messages: list[dict]) -> WorkClaim:
    items = messages if isinstance(messages, list) else []
    intent = ""
    for message in reversed(items):
        if isinstance(message, dict) and str(message.get("role") or "") == "user":
            intent = _normalize(_text(message.get("content")))
            break
    inputs = tuple(
        _text(message.get("content"))
        for message in items
        if isinstance(message, dict) and str(message.get("role") or "") == "tool" and _text(message.get("content")).strip()
    )
    return WorkClaim(intent=intent, inputs=inputs, servable=bool(intent) and bool(inputs))


def ledger_key(claim: WorkClaim, model_ref: str, *, org_id: int = 0) -> str:
    if not isinstance(claim, WorkClaim) or not claim.servable:
        return ""
    return work_fingerprint(task_intent=claim.intent, inputs=list(claim.inputs), model_ref=model_ref, org_id=org_id)


def should_store(*, completion_tokens: int, verified: bool, finish_reason: str) -> bool:
    try:
        tokens = int(completion_tokens)
    except (TypeError, ValueError):
        tokens = 0
    return bool(verified) and tokens > 0 and str(finish_reason or "") in _CLEAN_FINISH


def entry_is_fresh(*, stored_at_epoch: float, now_epoch: float, ttl_seconds: float) -> bool:
    try:
        stored = float(stored_at_epoch)
        now = float(now_epoch)
        ttl = float(ttl_seconds)
    except (TypeError, ValueError):
        return False
    if ttl <= 0.0:
        return True
    return (now - stored) <= ttl


def _age_bucket(age_seconds: float) -> str:
    if age_seconds < 0.0:
        return "fresh"
    if age_seconds < _HOUR_SECONDS:
        return "under_1h"
    if age_seconds < _DAY_SECONDS:
        return "under_1d"
    return "over_1d"


def serve_provenance(*, fingerprint: str, stored_at_epoch: float, hits: int) -> dict:
    head = str(fingerprint or "")[:_PROVENANCE_HEAD]
    try:
        stored = float(stored_at_epoch)
    except (TypeError, ValueError):
        stored = 0.0
    try:
        prior_hits = max(0, int(hits))
    except (TypeError, ValueError):
        prior_hits = 0
    return {
        "source": "byte_ledger",
        "fingerprint_head": head,
        "stored_at_epoch": stored,
        "age_bucket": _age_bucket(time.time() - stored),
        "prior_hits": prior_hits,
    }
