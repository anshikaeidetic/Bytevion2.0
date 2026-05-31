"""Byte online router policy — a per-(intent_class, risk_state, preset) Beta-Bernoulli head
that turns the static Phase 1 win-probability model into a self-improving online policy.

This is pure Python (no extra dependency, no I/O). The decision-time path draws a sample for the
two arms (route-strong vs route-efficiency), blends it toward the Phase 1 point estimate, and
shrinks the perturbation as the arm accumulates samples so the policy converges to the learned
model. The write path bumps the Beta posteriors from a multi-objective reward computed from the
realized quality / cost / latency, weighted per preset (the preset is the cost/quality knob).

Every function is deterministic given an injected ``rng`` so the policy is unit-testable. The
heuristic terminal fallback and the Phase 1 point estimate are never altered here; this module
only produces a bounded perturbation and a posterior bump.
"""

from __future__ import annotations

import random

# Decay constant for the exploration weight: at n_samples == K the explore weight is halved.
_DECAY_K = 40.0

# Reward normalization scales (signed deltas are squashed into a bounded contribution so a single
# large outlier cannot dominate the posterior). cost in USD, latency in milliseconds.
_COST_SCALE_USD = 0.01
_LATENCY_SCALE_MS = 4000.0

# Quality term: a passing verifier earns a positive base plus the (already [0,1]) guard score; a
# failing verifier earns a symmetric negative. Kept inside [-1, 1] before the trade-off penalties.
_QUALITY_PASS_BASE = 0.5
_QUALITY_FAIL_BASE = -0.5

_PASS_QUALITY_STATES = frozenset({"quality_held", "quality_improved", "passed_verification", "passed_basic"})


def _beta_sample(alpha: float, beta: float, rng: random.Random) -> float:
    """Draw a single Beta(alpha, beta) variate via the gamma ratio Beta(a,b) = G(a)/(G(a)+G(b)).
    Guards degenerate shape params so a fresh (1,1) prior samples uniformly on [0,1]."""
    a = max(1e-6, float(alpha))
    b = max(1e-6, float(beta))
    ga = rng.gammavariate(a, 1.0)
    gb = rng.gammavariate(b, 1.0)
    total = ga + gb
    if total <= 0.0:
        return 0.5
    return ga / total


def thompson_sample_strong(
    alpha_strong: float,
    beta_strong: float,
    alpha_eff: float,
    beta_eff: float,
    rng: random.Random,
) -> float:
    """Sampled P(routing to the strong lane is worth it) in [0,1].

    Draws an expected-reward variate for each arm from its Beta posterior and maps the strong
    arm's relative standing to a probability. With symmetric posteriors the two draws are
    exchangeable, so the result centers on 0.5; as the strong arm's wins accumulate its draw
    dominates and the probability rises toward 1.
    """
    draw_strong = _beta_sample(alpha_strong, beta_strong, rng)
    draw_eff = _beta_sample(alpha_eff, beta_eff, rng)
    total = draw_strong + draw_eff
    if total <= 0.0:
        return 0.5
    return max(0.0, min(1.0, draw_strong / total))


def objective_weights(preset: str) -> tuple[float, float]:
    """(lambda, mu): the cost and latency penalty weights for the reward, keyed by preset.

    max_savings / maximum weight cost heavily and latency lightly; lowest_latency does the
    reverse; reliability_first drives both toward zero so quality dominates; balanced keeps both
    moderate. Ordering (max_savings cost weight > reliability_first cost weight) is load-bearing
    for the policy's per-preset trade-off and is asserted by the tests.
    """
    key = str(preset or "balanced").strip().lower()
    if key in {"max_savings", "maximum"}:
        return 1.0, 0.15
    if key == "lowest_latency":
        return 0.15, 1.0
    if key == "reliability_first":
        return 0.02, 0.02
    return 0.5, 0.5


def reward(
    *,
    quality_state: str,
    quality_score: float,
    cost_delta_usd: float,
    latency_delta_ms: int,
    ttft_ms: int,
    preset: str,
) -> float:
    """Multi-objective reward in [-1, 1]: quality_term - lambda(preset)*cost_term - mu(preset)*latency_term.

    Sign convention follows the realized signed deltas already finalized per request:
    ``cost_delta_usd`` < 0 means the efficiency lane spent less than the strong/direct baseline
    (a positive reward contribution), and ``latency_delta_ms`` < 0 means it was faster. A passing
    verifier with a high guard score yields a positive quality term; a failing verifier a negative
    one. ttft is folded into the latency term as a light tie-breaker. The result is clamped so a
    single arm bump stays bounded.
    """
    lam, mu = objective_weights(preset)
    normalized_state = str(quality_state or "").strip().lower()
    score = max(0.0, min(1.0, float(quality_score or 0.0)))
    passed = normalized_state in _PASS_QUALITY_STATES
    quality_term = (_QUALITY_PASS_BASE + 0.5 * score) if passed else (_QUALITY_FAIL_BASE - 0.5 * (1.0 - score))
    # A lower realized cost/latency is good, so subtracting a positive*signed-delta rewards
    # negative deltas. tanh-style squashing via a bounded linear clamp keeps each term in [-1, 1].
    cost_term = max(-1.0, min(1.0, float(cost_delta_usd) / _COST_SCALE_USD))
    latency_units = float(latency_delta_ms) + 0.25 * float(max(0, int(ttft_ms or 0)))
    latency_term = max(-1.0, min(1.0, latency_units / _LATENCY_SCALE_MS))
    value = quality_term - lam * cost_term - mu * latency_term
    return max(-1.0, min(1.0, value))


def to_action(reward_value: float) -> int:
    """Map a reward to the dueling win label: 1 == the efficiency lane won (strong was not worth
    it), 0 == the strong lane won. A non-negative reward means efficiency held up at lower cost."""
    return 1 if float(reward_value) >= 0.0 else 0


def decay(n_samples: int) -> float:
    """Exploration decay factor in (0, 1]: 1 / (1 + n_samples / K). Full weight at zero samples,
    halved at K samples, asymptotically zero as the arm is learned."""
    n = max(0, int(n_samples))
    return 1.0 / (1.0 + (n / _DECAY_K))


def posterior_blend(
    point_score: float,
    sampled_strong: float,
    n_samples: int,
    explore_pct: float,
) -> float:
    """Blend the Phase 1 point estimate with the Thompson sample, shrinking toward the point
    estimate as samples accumulate.

    explore_weight = explore_pct * decay(n_samples), so the perturbation is bounded by
    ``explore_pct`` at cold start and decays to zero as the arm is learned. With explore_pct == 0
    the result equals ``point_score`` exactly (no perturbation), preserving the Phase 1 behavior.
    """
    point = max(0.0, min(1.0, float(point_score)))
    sample = max(0.0, min(1.0, float(sampled_strong)))
    weight = max(0.0, min(1.0, float(explore_pct))) * decay(n_samples)
    blended = (1.0 - weight) * point + weight * sample
    return max(0.0, min(1.0, blended))
