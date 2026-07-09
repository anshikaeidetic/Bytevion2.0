"""In-process per-channel health store for Byte provider arbitrage (best-execution layer).

Mirrors the per-host circuit-breaker store in native_adapters: a process-local dict keyed by
(organization, canonical_model, provider_channel), updated on every finalized request and read when
the arbitrage layer ranks channels by viability-adjusted price.

What this store holds is the latency / error / consecutive-failure EWMA only. It deliberately does NOT
hold headroom (live concurrency/rate headroom is owned by native_adapters; the parent feeds a
``headroom_for_host`` accessor into the ChannelHealth it builds) and does NOT hold verifier pass-rate
or quality drift (those come from the persisted ByteModelCapabilityObservation / ledger the parent
joins in). Keeping this store latency-only matches the breaker's "fast, local, lossy" role: it survives
only for the life of the process and is rebuilt from live traffic, so a restart simply falls back to
the cold-start parity prior in viability.py.

Latency uses a Peak-EWMA: the EWMA is pulled UP fast toward a new sample when the sample is slower than
the current estimate (peaks register immediately) and decays DOWN gently when faster (recovery is
earned over several requests). This is the same bias real load balancers use so a single slow spike is
not instantly forgotten. ttft_ms, when supplied, is tracked the same way for observability.

No external dependencies beyond the stdlib clock; safe to import from anywhere. Byte branding only.
"""

from __future__ import annotations

import threading
from typing import Any

# EWMA smoothing factors. The DOWN factor (recovery) is smaller than the UP factor (degradation) so the
# estimate climbs quickly on a slow sample and falls slowly on a fast one (Peak-EWMA bias).
_EWMA_ALPHA_UP = 0.5
_EWMA_ALPHA_DOWN = 0.2
# Error-rate EWMA smoothing (symmetric; a single failure should move it meaningfully but not pin it).
_ERROR_ALPHA = 0.2

# (scope_id, canonical_model, provider_channel) -> mutable health dict. Scope zero preserves the
# standalone helper contract; production callers use the organization id.
_CHANNEL_HEALTH: dict[tuple[int, str, str], dict[str, Any]] = {}
# Guards _CHANNEL_HEALTH against concurrent finalize() callers (the gateway finalizes requests from a
# threadpool). Cheap: held only for the dict mutation, never across I/O.
_LOCK = threading.Lock()


def _key(canonical: str, channel: str, scope_id: int = 0) -> tuple[int, str, str]:
    return (int(scope_id or 0), str(canonical or ""), str(channel or ""))


def _peak_ewma(prev: float, sample: float) -> float:
    """Peak-EWMA update: jump UP fast toward a slower sample, decay DOWN gently toward a faster one.

    First sample (prev <= 0) seeds the estimate directly.
    """
    sample = max(0.0, float(sample))
    if prev <= 0.0:
        return sample
    alpha = _EWMA_ALPHA_UP if sample >= prev else _EWMA_ALPHA_DOWN
    return prev + alpha * (sample - prev)


def record_channel_outcome(
    canonical: str,
    channel: str,
    latency_ms: float,
    ok: bool,
    ttft_ms: float | None = None,
    *,
    scope_id: int = 0,
) -> None:
    """Fold one finalized request outcome into the (canonical, channel) health.

    latency_ms: end-to-end latency for this request (clamped at 0).
    ok: True iff the request succeeded (no transport/provider/quality-hard failure). Resets the
        consecutive-failure run; False increments it.
    ttft_ms: optional time-to-first-token, EWMA-tracked the same way when > 0.

    Defensive: an empty canonical AND empty channel is a no-op (nothing useful to key on); a bad
    latency is coerced rather than raised. Never throws - finalize must not fail on telemetry.
    """
    canonical_s = str(canonical or "")
    channel_s = str(channel or "")
    if not canonical_s and not channel_s:
        return
    try:
        lat = max(0.0, float(latency_ms))
    except (TypeError, ValueError):
        lat = 0.0
    success = bool(ok)

    key = _key(canonical_s, channel_s, scope_id)
    with _LOCK:
        state = _CHANNEL_HEALTH.setdefault(
            key,
            {
                "avg_latency_ms": 0.0,
                "ewma_latency_ms": 0.0,
                "ewma_ttft_ms": 0.0,
                "error_rate": 0.0,
                "request_count": 0,
                "consecutive_failures": 0,
            },
        )
        count = int(state.get("request_count") or 0)
        next_count = count + 1
        # Simple running mean for avg_latency_ms (parity with the persisted observation's mean), and a
        # Peak-EWMA for the reactive latency signal viability scoring consumes.
        state["avg_latency_ms"] = ((float(state.get("avg_latency_ms") or 0.0) * count) + lat) / next_count
        state["ewma_latency_ms"] = _peak_ewma(float(state.get("ewma_latency_ms") or 0.0), lat)
        if ttft_ms is not None:
            try:
                ttft = max(0.0, float(ttft_ms))
            except (TypeError, ValueError):
                ttft = 0.0
            if ttft > 0.0:
                state["ewma_ttft_ms"] = _peak_ewma(float(state.get("ewma_ttft_ms") or 0.0), ttft)
        # Error-rate EWMA: 0.0 on success, 1.0 on failure, seeded directly on the first observation so a
        # first failure reads as a high error rate rather than a fractional one.
        err_sample = 0.0 if success else 1.0
        if count == 0:
            state["error_rate"] = err_sample
        else:
            prev_err = float(state.get("error_rate") or 0.0)
            state["error_rate"] = prev_err + _ERROR_ALPHA * (err_sample - prev_err)
        if success:
            state["consecutive_failures"] = 0
        else:
            state["consecutive_failures"] = int(state.get("consecutive_failures") or 0) + 1
        state["request_count"] = next_count


def channel_health_snapshot(canonical: str, channel: str, *, scope_id: int = 0) -> dict[str, Any]:
    """Return a plain copy of the (canonical, channel) health, or an empty/cold snapshot when the
    channel has not been observed in this process. The shape matches the fields ChannelHealth consumes
    from this store (the parent merges in headroom, verifier_pass_rate and quality_drift before
    constructing ChannelHealth)."""
    key = _key(canonical, channel, scope_id)
    with _LOCK:
        state = _CHANNEL_HEALTH.get(key)
        if state is None:
            return {
                "avg_latency_ms": 0.0,
                "ewma_latency_ms": 0.0,
                "ewma_ttft_ms": 0.0,
                "error_rate": 0.0,
                "request_count": 0,
                "consecutive_failures": 0,
            }
        return dict(state)


def reset_channel_health() -> None:
    """Test helper -- drop all in-process channel health."""
    with _LOCK:
        _CHANNEL_HEALTH.clear()
