"""Byte provider-arbitrage viability scoring (best-execution layer). Pure, deterministic, no I/O -
mirrors byte_router.ranking style.

Raw price is necessary but not sufficient for a channel swap. A channel that is fractionally cheaper
but slower, flakier, or quality-degraded is NOT a real saving - it just relocates the cost onto
latency and retries. This module turns the per-channel health a caller has measured into a single
viability score in (0, 1] and a viability-adjusted "effective price", and exposes the never-worse
admission gate that keeps the arbitrage layer from ever moving traffic onto a materially worse
channel.

Design rules:
  * Pure functions, no clock, no network, no DB - the caller measures health and hands it in.
  * Under-observed channels (request_count below the observation floor) get a conservative parity
    prior (~0.9, never above 1.0) instead of a measured score, so a brand-new cheap channel cannot
    win on optimism alone. The never-worse gate then refuses to admit it over the incumbent until it
    has actually cleared the floor.
  * Worse health strictly lowers the score (monotonic) so cheaper-but-unhealthy loses to
    slightly-pricier-but-healthy once effective price is compared.
  * On any malformed input, callers must prefer keeping the incumbent - the helpers here degrade to
    the parity prior / a non-admissible verdict rather than raising.

Byte branding only.
"""

from __future__ import annotations

from dataclasses import dataclass

# Reuse the router's clamp so the viability math shares one definition with ranking/feature scoring.
from byte_router.engine import _clamp

# Cold-start parity prior: an under-observed channel is treated as roughly at parity with a healthy
# incumbent (never above it). Kept below 1.0 so a measured-healthy incumbent at score 1.0 is never
# displaced purely by an unobserved candidate's prior, and so the prior itself reads as "assume fine,
# but do not reward".
_COLD_START_PRIOR = 0.9

# Latency target floor (ms). Below this an EWMA latency incurs no penalty (penalty term == 1.0); above
# it the penalty is target/ewma, i.e. 2x the target latency halves the latency term. Chosen to match
# the order of magnitude of the router's capability latency scale without coupling to it.
_DEFAULT_TARGET_LATENCY_MS = 1500.0

# Per-consecutive-failure multiplicative decay applied to the score. Three consecutive failures pull
# the score to ~0.73x; it is a soft signal layered on top of the measured error_rate, not the breaker
# (the breaker hard-skips a host; this just de-prioritises a wobbling but still-open channel).
_FAILURE_DECAY = 0.9

# Division guard, shared spirit with ranking._EPS.
_EPS = 1e-9

# Default viability term weights. Each weight is an exponent in (0, 1] on its already-normalized term,
# so a weight < 1 softens that term's influence and a weight of 0 would neutralise it. Defaults give
# verifier pass-rate and error-rate the most say (quality/correctness), latency and headroom a
# moderate say, and quality drift a light touch.
_DEFAULT_WEIGHTS: dict[str, float] = {
    "verifier_pass_rate": 1.0,
    "error_rate": 1.0,
    "latency": 0.6,
    "headroom": 0.5,
    "quality_drift": 0.7,
}

# Never-worse gate tolerances. A candidate may be at most this much worse than the incumbent on each
# axis and still be admissible; beyond it the candidate is "materially worse" and is held out.
_NW_PASS_RATE_EPS = 0.02          # verifier pass-rate may be at most 2 pts below incumbent.
_NW_LATENCY_REL_TOLERANCE = 0.25  # EWMA latency may be at most 25% above incumbent.
_NW_LATENCY_ABS_FLOOR_MS = 50.0   # ...but always allow at least a 50ms absolute slack (small-N noise).
_NW_ERROR_RATE_EPS = 0.02         # error-rate may be at most 2 pts above incumbent.


@dataclass(frozen=True)
class ChannelHealth:
    """Measured health of one provider channel (one canonical model on one provider lane).

    All fields are plain measured/derived signals the caller already tracks; this dataclass just names
    them so viability scoring and the never-worse gate share one contract.

    avg_latency_ms: simple mean end-to-end latency.
    ewma_latency_ms: Peak-EWMA end-to-end latency (the latency signal scoring/gating actually use; it
        reacts faster to a degrading channel than the simple mean).
    p95_latency_ms: tail latency (carried for observability / future tail-aware gating; not scored
        today).
    error_rate: fraction of recent requests that failed (0..1).
    verifier_pass_rate: fraction of recent requests that passed the quality gate (0..1).
    request_count: number of observations behind these signals (drives the cold-start prior).
    headroom: remaining concurrency/rate headroom on the lane (0..1; 1 == fully idle). The caller
        derives this (e.g. from native_adapters concurrency), this module only consumes it.
    consecutive_failures: current run of back-to-back failures (soft de-prioritisation signal).
    quality_drift: measured downward drift in quality vs the channel's own baseline (0..1; 0 == no
        drift). Distinct from error_rate: a channel can answer with no errors yet drift in quality.
    """

    avg_latency_ms: float = 0.0
    ewma_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    error_rate: float = 0.0
    verifier_pass_rate: float = 1.0
    request_count: int = 0
    headroom: float = 1.0
    consecutive_failures: int = 0
    quality_drift: float = 0.0


def _coerce_health(health: ChannelHealth | None) -> ChannelHealth | None:
    """Return ``health`` if it is a usable ChannelHealth, else None. Defensive: a caller that hands in
    a dict-shaped or None health must not crash scoring."""
    if isinstance(health, ChannelHealth):
        return health
    return None


def viability_score(
    health: ChannelHealth | None,
    *,
    floor_requests: int = 20,
    target_latency_ms: float = _DEFAULT_TARGET_LATENCY_MS,
    weights: dict[str, float] | None = None,
) -> float:
    """Collapse a channel's health into a viability multiplier in (0, 1].

    Cold start: when ``health`` is missing/invalid, or its ``request_count`` is below
    ``floor_requests``, return the conservative parity prior (~0.9, always < 1.0). An under-observed
    channel is assumed roughly fine but is never rewarded above a measured-healthy incumbent, and the
    never-worse gate will still refuse to admit it until it clears the floor.

    Observed: multiply the normalized terms - verifier_pass_rate, (1 - error_rate), a latency penalty
    clamp(target / max(ewma, target)), headroom, (1 - quality_drift), and a consecutive-failure decay.
    Each behavioural term is raised to its (0, 1] weight so the weights soften influence without ever
    flipping monotonicity: every term is in [0, 1], so a smaller value can only lower the product.
    The result is clamped into (eps, 1]; it never reaches 0 (so effective_price stays finite) and
    never exceeds 1 (so a healthy channel's effective price never undercuts its raw price).
    """
    h = _coerce_health(health)
    floor = max(0, int(floor_requests))
    if h is None or int(h.request_count or 0) < floor:
        # Parity prior; clamp guards against a caller passing a silly _COLD_START_PRIOR override path.
        return _clamp(_COLD_START_PRIOR, _EPS, 1.0)

    w = dict(_DEFAULT_WEIGHTS)
    if weights:
        for key, value in weights.items():
            if key in w:
                # Exponent weight: keep in [0, 1] so a term can be softened/neutralised but never
                # inverted into a reward for worse health.
                w[key] = _clamp(float(value))

    target = max(_EPS, float(target_latency_ms))
    ewma = max(0.0, float(h.ewma_latency_ms or 0.0))
    # Below target -> no penalty (1.0); above target -> target/ewma in (0, 1).
    latency_term = _clamp(target / max(ewma, target))

    pass_rate = _clamp(float(h.verifier_pass_rate if h.verifier_pass_rate is not None else 1.0))
    error_term = _clamp(1.0 - float(h.error_rate or 0.0))
    headroom_term = _clamp(float(h.headroom if h.headroom is not None else 1.0))
    drift_term = _clamp(1.0 - float(h.quality_drift or 0.0))

    score = 1.0
    score *= pass_rate ** w["verifier_pass_rate"]
    score *= error_term ** w["error_rate"]
    score *= latency_term ** w["latency"]
    score *= headroom_term ** w["headroom"]
    score *= drift_term ** w["quality_drift"]

    failures = max(0, int(h.consecutive_failures or 0))
    if failures:
        score *= _FAILURE_DECAY ** failures

    return _clamp(score, _EPS, 1.0)


def effective_price(weighted_price: float, score: float) -> float:
    """Viability-adjusted price used for best-execution ranking: a less-viable channel's price is
    inflated so a cheap-but-unhealthy channel loses to a slightly-pricier-but-healthy one.

    effective = weighted_price / max(score, eps). Because ``score`` is in (0, 1], effective price is
    always >= the raw weighted price; a perfectly healthy channel (score == 1) keeps its raw price.
    The eps guard keeps the result finite even for a pathological zero score.
    """
    safe_price = max(0.0, float(weighted_price or 0.0))
    safe_score = max(_EPS, float(score))
    return safe_price / safe_score


def never_worse(
    candidate: ChannelHealth | None,
    incumbent: ChannelHealth | None,
    *,
    eps: float = _NW_PASS_RATE_EPS,
    latency_rel_tolerance: float = _NW_LATENCY_REL_TOLERANCE,
    latency_abs_floor_ms: float = _NW_LATENCY_ABS_FLOOR_MS,
    error_rate_eps: float = _NW_ERROR_RATE_EPS,
    floor_requests: int = 20,
) -> bool:
    """THE never-worse admission gate. Return True iff moving traffic onto ``candidate`` cannot make
    the user materially worse off than staying on ``incumbent``.

    A candidate is admissible only when ALL hold:
      * it has cleared the observation floor (``request_count >= floor_requests``) - an under-observed
        channel is never admitted over a live incumbent on price alone;
      * its verifier_pass_rate is >= incumbent's minus ``eps`` (quality not materially worse);
      * its EWMA latency is not materially higher than the incumbent's - at most
        ``incumbent_ewma * (1 + latency_rel_tolerance)``, with an absolute ``latency_abs_floor_ms``
        slack so small-N latency noise on a fast lane does not block an otherwise-fine swap;
      * its error_rate is not materially higher than the incumbent's (within ``error_rate_eps``).

    Defensive: if either health is missing/invalid, return False (hold the incumbent). When the
    incumbent has no measured latency yet, the latency axis is satisfied by the absolute floor alone.
    """
    cand = _coerce_health(candidate)
    inc = _coerce_health(incumbent)
    if cand is None or inc is None:
        return False

    floor = max(0, int(floor_requests))
    if int(cand.request_count or 0) < floor:
        return False

    cand_pass = _clamp(float(cand.verifier_pass_rate if cand.verifier_pass_rate is not None else 1.0))
    inc_pass = _clamp(float(inc.verifier_pass_rate if inc.verifier_pass_rate is not None else 1.0))
    if cand_pass < inc_pass - max(0.0, float(eps)):
        return False

    cand_err = _clamp(float(cand.error_rate or 0.0))
    inc_err = _clamp(float(inc.error_rate or 0.0))
    if cand_err > inc_err + max(0.0, float(error_rate_eps)):
        return False

    cand_lat = max(0.0, float(cand.ewma_latency_ms or 0.0))
    inc_lat = max(0.0, float(inc.ewma_latency_ms or 0.0))
    allowed_lat = inc_lat * (1.0 + max(0.0, float(latency_rel_tolerance))) + max(0.0, float(latency_abs_floor_ms))
    # Final axis: candidate latency must not be materially higher than the incumbent's allowance.
    return cand_lat <= allowed_lat
