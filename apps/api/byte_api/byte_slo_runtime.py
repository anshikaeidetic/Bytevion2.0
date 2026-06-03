from __future__ import annotations

import threading
import time
from dataclasses import dataclass

# Recognized SLO classes. Anything outside this set is treated as "interactive".
_SLO_CLASSES = frozenset({"interactive", "streaming", "repair", "batch", "background", "code"})

# Per-attempt floor (seconds, expressed in ms). The last fallback attempt always
# receives at least this much wall-clock so a tight remaining budget can never
# starve a normal request mid-flight.
_ATTEMPT_FLOOR_MS = 2000

# Deadline floor so a tuned policy never carves the full timeout down to a value
# that would cut a healthy request short. Stays well above the per-attempt floor.
_DEADLINE_FLOOR_MS = 8000

# Default fallback depth — matches the depth used before this runtime existed.
_DEFAULT_MAX_FALLBACKS = 8

# Per-class shaping of the full timeout into (deadline, ttft, hedge_delay).
# Each factor is a fraction of the full request timeout in milliseconds.
#   deadline_factor  -> how much of the full timeout the whole request may take
#   ttft_factor      -> first-token budget as a fraction of that deadline
#   hedge_factor     -> when a hedge may fire, as a fraction of that deadline
#   max_fallbacks    -> fallback depth allowed for the class
_CLASS_SHAPE = {
    "interactive": (0.85, 0.45, 0.55, 6),
    "code": (0.85, 0.45, 0.55, 6),
    "streaming": (0.95, 0.25, 0.60, 6),
    "repair": (0.90, 0.50, 0.60, 8),
    "batch": (1.00, 0.90, 0.95, 8),
    "background": (1.00, 0.90, 0.95, 8),
}


@dataclass(frozen=True)
class SloPolicy:
    """Immutable budget envelope for a single inbound request.

    All fields are wall-clock milliseconds except the booleans / counts. The
    policy is advisory: callers clamp their own per-attempt timeout against it
    and decide whether a hedge is permitted. It never carries I/O or state.
    """

    deadline_ms: int
    ttft_deadline_ms: int
    hedge_delay_ms: int
    hedge_enabled: bool
    max_fallbacks: int


def _full_timeout_ms(settings) -> int:
    """Full per-request timeout in ms, mirroring today's behavior.

    Falls back to a safe positive value if the setting is missing or unreadable
    so this helper can never raise into a caller.
    """
    try:
        raw = float(getattr(settings, "request_timeout_seconds", 60.0) or 0.0)
    except (TypeError, ValueError):
        raw = 60.0
    if raw <= 0.0:
        raw = 60.0
    return int(raw * 1000)


def _flag(settings, name: str) -> bool:
    return bool(getattr(settings, name, False))


def slo_policy_for_class(slo_class: str, settings) -> SloPolicy:
    """Derive the budget envelope for a request class.

    Cold default (scheduler disabled) is identical to pre-runtime behavior:
    the deadline equals the full timeout, the TTFT deadline equals the deadline,
    the hedge delay equals the deadline (so a hedge can never fire), hedging is
    off, and the fallback depth is the historical default. When the scheduler is
    enabled, the full timeout is shaped per class but the deadline is always kept
    within [floor, full timeout] so a tuned policy can never cut a healthy
    request short.
    """
    full_ms = _full_timeout_ms(settings)

    if not _flag(settings, "slo_scheduler_v2_enabled"):
        return SloPolicy(
            deadline_ms=full_ms,
            ttft_deadline_ms=full_ms,
            hedge_delay_ms=full_ms,
            hedge_enabled=False,
            max_fallbacks=_DEFAULT_MAX_FALLBACKS,
        )

    key = slo_class if slo_class in _SLO_CLASSES else "interactive"
    deadline_factor, ttft_factor, hedge_factor, max_fallbacks = _CLASS_SHAPE[key]

    # Deadline is clamped into [floor, full] so it is never shorter than a safe
    # floor and never longer than the timeout used today.
    deadline_floor = min(_DEADLINE_FLOOR_MS, full_ms)
    deadline_ms = int(full_ms * deadline_factor)
    deadline_ms = max(deadline_floor, min(deadline_ms, full_ms))

    ttft_deadline_ms = max(1, min(int(deadline_ms * ttft_factor), deadline_ms))
    hedge_delay_ms = max(1, min(int(deadline_ms * hedge_factor), deadline_ms))

    hedge_enabled = _flag(settings, "slo_scheduler_v2_enabled") and _flag(settings, "slo_hedge_enabled")
    if not hedge_enabled:
        # With hedging off, push the trigger to the deadline so it can never fire.
        hedge_delay_ms = deadline_ms

    return SloPolicy(
        deadline_ms=deadline_ms,
        ttft_deadline_ms=ttft_deadline_ms,
        hedge_delay_ms=hedge_delay_ms,
        hedge_enabled=hedge_enabled,
        max_fallbacks=max_fallbacks,
    )


def remaining_budget_ms(deadline_ms: int, started_perf: float, now_perf: float | None = None) -> int:
    """Milliseconds left before the deadline, clamped at zero.

    ``started_perf`` and ``now_perf`` are ``time.perf_counter()`` readings. The
    current reading is injectable so callers / tests can be fully deterministic.
    """
    current = time.perf_counter() if now_perf is None else now_perf
    elapsed_ms = int((current - started_perf) * 1000)
    return max(0, int(deadline_ms) - elapsed_ms)


def attempt_timeout_seconds(remaining_ms: int, floor_ms: int = _ATTEMPT_FLOOR_MS) -> float:
    """Per-attempt timeout in seconds, never below the floor.

    Guarantees the final fallback attempt still gets at least ``floor_ms``, while
    a healthy remaining budget passes straight through. The result is always less
    than or equal to the full per-attempt timeout used today because the remaining
    budget is itself bounded by the deadline.
    """
    safe_floor = floor_ms if floor_ms > 0 else _ATTEMPT_FLOOR_MS
    return max(safe_floor, int(remaining_ms)) / 1000.0


def capacity_from_pct(pct: float, scale: int = 100) -> int:
    """Token-bucket capacity derived from a 0..1 percentage.

    pct ``0.0`` yields capacity ``0`` (hedging fully disabled). Out-of-range or
    unreadable input is clamped into ``[0, scale]`` so it never raises.
    """
    try:
        value = float(pct)
    except (TypeError, ValueError):
        return 0
    if value <= 0.0:
        return 0
    if value >= 1.0:
        return int(scale)
    return int(value * scale)


class HedgeBudget:
    """Process-local token bucket gating hedge launches per organization.

    Capacity is derived from a 0..1 percentage (``settings.slo_hedge_budget_pct``
    semantics): with pct ``0.0`` capacity is ``0`` and :meth:`try_consume` always
    returns ``False`` so a hedge never fires. Counters are per ``org_id`` and
    guarded by a lock; every operation is best-effort and never raises.
    """

    def __init__(self, capacity: int | None = None, pct: float | None = None, scale: int = 100) -> None:
        if capacity is not None:
            resolved = int(capacity)
        elif pct is not None:
            resolved = capacity_from_pct(pct, scale)
        else:
            resolved = 0
        self._capacity = max(0, resolved)
        self._in_flight: dict[int, int] = {}
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def try_consume(self, org_id: int) -> bool:
        """Reserve one hedge slot for ``org_id``; ``False`` when at capacity."""
        if self._capacity <= 0:
            return False
        try:
            key = int(org_id)
        except (TypeError, ValueError):
            return False
        with self._lock:
            used = self._in_flight.get(key, 0)
            if used >= self._capacity:
                return False
            self._in_flight[key] = used + 1
            return True

    def refund(self, org_id: int) -> None:
        """Return a previously reserved slot; safe to over-call."""
        try:
            key = int(org_id)
        except (TypeError, ValueError):
            return
        with self._lock:
            used = self._in_flight.get(key, 0)
            if used <= 1:
                self._in_flight.pop(key, None)
            else:
                self._in_flight[key] = used - 1

    def in_flight(self, org_id: int) -> int:
        """Slots currently reserved for ``org_id`` (diagnostics only)."""
        try:
            key = int(org_id)
        except (TypeError, ValueError):
            return 0
        with self._lock:
            return self._in_flight.get(key, 0)

    def reset(self) -> None:
        """Drop all reservations (test/teardown convenience)."""
        with self._lock:
            self._in_flight.clear()

    def configure(self, capacity: int | None = None, pct: float | None = None, scale: int = 100) -> None:
        """Re-derive capacity in place without losing in-flight counters."""
        if capacity is not None:
            resolved = int(capacity)
        elif pct is not None:
            resolved = capacity_from_pct(pct, scale)
        else:
            resolved = 0
        with self._lock:
            self._capacity = max(0, resolved)


# Module-level singleton. Default capacity 0 => hedging disabled until a deploy
# wires real budget via ``HEDGE_BUDGET.configure(pct=settings.slo_hedge_budget_pct)``.
HEDGE_BUDGET = HedgeBudget(capacity=0)
