from __future__ import annotations

import hashlib
import time
import urllib.parse
from typing import Any

# Trip after `_BREAKER_FAILURE_THRESHOLD` failures within `_BREAKER_WINDOW_SECONDS`;
# stay open for `_BREAKER_OPEN_SECONDS`; first request after cooldown probes (half-open).
_BREAKER_STATE: dict[str, dict[str, Any]] = {}
_BREAKER_FAILURE_THRESHOLD = 5
_BREAKER_WINDOW_SECONDS = 60.0
_BREAKER_OPEN_SECONDS = 30.0


def _breaker_host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc or url


def _breaker_key(url: str, isolation_key: str | None = None) -> str:
    host = _breaker_host(url)
    scoped = str(isolation_key or "").strip()
    if not scoped:
        return host
    fingerprint = hashlib.sha256(scoped.encode("utf-8")).hexdigest()[:16]
    return f"{host}|key:{fingerprint}"


def breaker_is_open(url: str, isolation_key: str | None = None) -> bool:
    """Return True iff the breaker for this URL/scope is currently open."""
    state = _BREAKER_STATE.get(_breaker_key(url, isolation_key))
    if not state or state.get("opened_at") is None:
        return False
    now = time.monotonic()
    elapsed = now - state["opened_at"]
    if elapsed < _BREAKER_OPEN_SECONDS:
        return True
    # Cooldown elapsed -- allow one half-open probe; other callers fast-fail.
    if state.get("half_open_probe"):
        return True
    state["half_open_probe"] = True
    return False


def breaker_record_failure(url: str, isolation_key: str | None = None) -> None:
    now = time.monotonic()
    state = _BREAKER_STATE.setdefault(_breaker_key(url, isolation_key), {})
    first = state.get("first_failure_at")
    if first is None or (now - first) > _BREAKER_WINDOW_SECONDS:
        state["failures"] = 0
        state["first_failure_at"] = now
    state["failures"] = int(state.get("failures") or 0) + 1
    state["half_open_probe"] = False
    if state["failures"] >= _BREAKER_FAILURE_THRESHOLD:
        state["opened_at"] = now


def breaker_record_success(url: str, isolation_key: str | None = None) -> None:
    state = _BREAKER_STATE.get(_breaker_key(url, isolation_key))
    if not state:
        return
    state["failures"] = 0
    state["first_failure_at"] = None
    state["opened_at"] = None
    state["half_open_probe"] = False


def breaker_reset(url: str | None = None, isolation_key: str | None = None) -> None:
    """Test helper -- clear one URL/scope's state or all of them."""
    if url is None:
        _BREAKER_STATE.clear()
        return
    _BREAKER_STATE.pop(_breaker_key(url, isolation_key), None)
