"""Byte Execution Scheduler: same-model price-surface arbitrage and quota-aware throughput governance — never substitutes the model, only WHEN/WHERE/HOW it runs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_INTERACTIVE_SURFACES = frozenset({"byte", "byte_chat", "byte_compare"})
_BATCH_SURFACES = frozenset({"byte_batch"})
_LOW_QUOTA_RATIO = 0.15
_HEALTHY_QUOTA_RATIO = 0.5
_MAX_PACING_DELAY_MS = 5000
_MAX_RETRY_AFTER_MS = 120000
_DEFAULT_BACKOFF_MS = 200

_REMAINING_TOKEN_KEYS = (
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-remaining-requests",
    "ratelimit-remaining",
    "x-ratelimit-remaining",
)
_LIMIT_TOKEN_KEYS = (
    "x-ratelimit-limit-tokens",
    "x-ratelimit-limit-requests",
    "ratelimit-limit",
    "x-ratelimit-limit",
)
# Genuine retry-after directives only. The bare `ratelimit-reset` (IETF RateLimit-Reset)
# is a window countdown sent on EVERY response including 200s, so it must NOT live here —
# treating its presence as a throttle flagged healthy traffic. It stays in _RESET_KEYS and
# is only consulted for the wait magnitude once a real 429/Retry-After confirms a throttle.
_RETRY_AFTER_KEYS = ("retry-after", "x-ratelimit-retry-after")
_RESET_KEYS = (
    "x-ratelimit-reset-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset",
    "ratelimit-reset",
)
_STATUS_KEYS = ("status", "status-code", "x-status", ":status")

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class SurfaceChoice:
    name: str
    kind: str
    price_ratio: float
    reason: str


@dataclass(frozen=True)
class QuotaState:
    remaining_ratio: float
    throttled: bool
    detail: str
    # Provider-stated Retry-After translated to ms (0 = none parsed). Carried off the
    # rate-limit headers so pacing honors the real wait the provider asked for instead
    # of guessing from a local backoff constant.
    retry_after_ms: int = 0


def _lower_headers(headers: Any) -> dict[str, str]:
    if not isinstance(headers, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in headers.items():
        try:
            out[str(key).strip().lower()] = "" if value is None else str(value).strip()
        except Exception:
            continue
    return out


def _first_present(headers: dict[str, str], keys: tuple[str, ...]) -> str:
    for key in keys:
        if key in headers and headers[key] != "":
            return headers[key]
    return ""


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if not isinstance(value, str):
        return None
    match = _NUMBER_RE.search(value)
    if not match:
        return None
    try:
        return float(match.group(0))
    except (TypeError, ValueError):
        return None


def _clamp_ratio(value: float) -> float:
    return min(1.0, max(0.0, value))


def classify_urgency(*, surface: str, metadata: dict, stream: bool) -> str:
    """Tier a request by how long it can wait: interactive (live), deferrable, or background (batch/offline). Unknown stays interactive — a live turn never waits."""
    surface_name = str(surface or "").strip().lower()
    meta = metadata if isinstance(metadata, dict) else {}
    execution = str(meta.get("byte_execution") or "").strip().lower()
    if bool(stream) or surface_name in _INTERACTIVE_SURFACES or meta.get("interactive") is True:
        return "interactive"
    if execution == "batch" or surface_name in _BATCH_SURFACES or meta.get("byte_offline") is True:
        return "background"
    if execution in {"deferrable", "deferred"} or meta.get("deferrable") is True:
        return "deferrable"
    return "interactive"


def _passthrough_choice() -> SurfaceChoice:
    return SurfaceChoice(name="", kind="sync", price_ratio=1.0, reason="no_alternate_surface")


def _normalize_surface(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    name = str(entry.get("name") or "").strip()
    if not name:
        return None
    kind = str(entry.get("kind") or "sync").strip().lower()
    price_ratio = _to_float(entry.get("price_ratio"))
    latency = _to_float(entry.get("expected_latency_ms"))
    return {
        "name": name,
        "kind": kind if kind in {"sync", "batch", "offpeak"} else "sync",
        "price_ratio": 1.0 if price_ratio is None else max(0.0, price_ratio),
        "expected_latency_ms": 0 if latency is None else max(0, int(latency)),
        "available": entry.get("available") is not False,
    }


def select_surface(*, urgency: str, surfaces: list[dict], latency_budget_ms: int) -> SurfaceChoice:
    """Choose the cheapest execution surface for the SAME model. Live turns stay within the latency budget (fastest if none fit); deferred/background take the cheapest regardless of latency."""
    candidates = [normalized for normalized in (_normalize_surface(entry) for entry in surfaces or []) if normalized]
    available = [entry for entry in candidates if entry["available"]]
    if not available:
        return _passthrough_choice()
    if str(urgency or "").strip().lower() == "interactive":
        budget = _to_float(latency_budget_ms)
        budget = None if budget is None or budget <= 0 else int(budget)
        within = available if budget is None else [entry for entry in available if entry["expected_latency_ms"] <= budget]
        if within:
            best = min(within, key=lambda entry: (entry["price_ratio"], entry["expected_latency_ms"], entry["name"]))
            return SurfaceChoice(name=best["name"], kind=best["kind"], price_ratio=best["price_ratio"], reason="interactive_cheapest_within_budget")
        fastest = min(available, key=lambda entry: (entry["expected_latency_ms"], entry["price_ratio"], entry["name"]))
        return SurfaceChoice(name=fastest["name"], kind=fastest["kind"], price_ratio=fastest["price_ratio"], reason="interactive_fastest_fallback")
    cheapest = min(available, key=lambda entry: (entry["price_ratio"], entry["expected_latency_ms"], entry["name"]))
    return SurfaceChoice(name=cheapest["name"], kind=cheapest["kind"], price_ratio=cheapest["price_ratio"], reason="deferred_cheapest")


def quota_pressure(headers: dict) -> QuotaState:
    """Read provider rate-limit headers defensively across shapes into a remaining ratio and a throttle flag. Unknown or garbage headers read as healthy (1.0, not throttled); never raises."""
    lowered = _lower_headers(headers)
    if not lowered:
        return QuotaState(remaining_ratio=1.0, throttled=False, detail="no_headers")
    status = _to_float(_first_present(lowered, _STATUS_KEYS))
    retry_after = _to_float(_first_present(lowered, _RETRY_AFTER_KEYS))
    throttled = status == 429.0 or (retry_after is not None and retry_after > 0.0)
    # Wait magnitude in ms, only meaningful when throttled. Prefer a genuine Retry-After; for a
    # 429 that ships only a reset countdown, fall back to that so we still honor the real window.
    # A reset countdown on a healthy (non-throttled) response is ignored — it is not a wait order.
    retry_after_ms = 0
    if throttled:
        wait_seconds = retry_after
        if wait_seconds is None or wait_seconds <= 0.0:
            wait_seconds = _to_float(_first_present(lowered, _RESET_KEYS))
        if wait_seconds is not None and wait_seconds > 0.0:
            retry_after_ms = int(wait_seconds * 1000)
    remaining = _to_float(_first_present(lowered, _REMAINING_TOKEN_KEYS))
    limit = _to_float(_first_present(lowered, _LIMIT_TOKEN_KEYS))
    if remaining is None:
        ratio = 0.0 if throttled else 1.0
        detail = "throttled_no_remaining" if throttled else "unknown_remaining"
        return QuotaState(remaining_ratio=ratio, throttled=throttled, detail=detail, retry_after_ms=retry_after_ms)
    if limit is not None and limit > 0:
        ratio = _clamp_ratio(remaining / limit)
        return QuotaState(remaining_ratio=ratio, throttled=throttled, detail="ratio_from_limit", retry_after_ms=retry_after_ms)
    if remaining <= 0:
        return QuotaState(remaining_ratio=0.0, throttled=throttled, detail="remaining_exhausted", retry_after_ms=retry_after_ms)
    return QuotaState(remaining_ratio=1.0, throttled=throttled, detail="remaining_only", retry_after_ms=retry_after_ms)


def pacing_delay_ms(*, quota: QuotaState, base_delay_ms: int = 0) -> int:
    """Deterministic, bounded pre-send delay: honor an active retry-after when throttled, a small ratio-scaled backoff as remaining quota nears the wall, otherwise zero."""
    if not isinstance(quota, QuotaState):
        return 0
    base = _to_float(base_delay_ms)
    base = 0 if base is None or base < 0 else int(base)
    if quota.throttled:
        # Honor the provider's stated Retry-After magnitude first; only fall back to the
        # caller's backoff (then the default) when the provider sent no usable value.
        stated = int(getattr(quota, "retry_after_ms", 0) or 0)
        retry = stated if stated > 0 else (base if base > 0 else _DEFAULT_BACKOFF_MS)
        return min(_MAX_RETRY_AFTER_MS, max(retry, _DEFAULT_BACKOFF_MS))
    ratio = _clamp_ratio(_to_float(quota.remaining_ratio) or 0.0)
    if ratio >= _LOW_QUOTA_RATIO:
        return 0
    scale = int(round((_LOW_QUOTA_RATIO - ratio) / _LOW_QUOTA_RATIO * 4)) + 1
    backoff = (base if base > 0 else _DEFAULT_BACKOFF_MS) * scale
    return min(_MAX_PACING_DELAY_MS, backoff)


def compression_intensity(quota: QuotaState) -> str:
    """Throughput-governor band fed to the context engine: standard above half quota, tightened in the mid band, aggressive once quota is scarce or throttled — more work per remaining token when quota is tight."""
    if not isinstance(quota, QuotaState):
        return "standard"
    if quota.throttled:
        return "aggressive"
    ratio = _clamp_ratio(_to_float(quota.remaining_ratio) or 0.0)
    if ratio > _HEALTHY_QUOTA_RATIO:
        return "standard"
    if ratio > _LOW_QUOTA_RATIO:
        return "tightened"
    return "aggressive"
