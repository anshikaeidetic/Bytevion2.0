"""Byte N-way router ranking (Phase 4). Pure, deterministic scoring that generalises the
2-model (cheapest-vs-priciest) pick to an argmax over ALL enabled, verified-priced aliases.

Each candidate is ranked by predicted quality-per-dollar (or quality-per-second for the
lowest_latency preset). Predicted quality is seeded from the measured verifier pass rate when an
alias has enough observations, otherwise from a cost-proxy prior that mirrors today's
"priciest == strongest" assumption. The learned win-probability score (Phase 1) acts as a
difficulty signal: harder prompts up-weight the stronger / pricier aliases.

No I/O, no external dependency — the caller fetches costs/observations and hands them in. Byte
branding only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Quality floor so a never-observed or zero-pass-rate alias still carries a small positive
# predicted quality (otherwise its quality-per-dollar collapses to 0 and it is never picked even
# when it is the only affordable option).
_MIN_QUALITY_FLOOR = 0.05
# Below this observation count an alias's measured verifier_pass_rate is NOT trusted; the
# cost-proxy prior is used instead. The caller passes the configured gate via `min_alias_requests`.
_DEFAULT_COLD_N = 30
# Division guard for the quality-per-cost / quality-per-latency objective.
_EPS = 1e-9
# Pessimistic latency prior (ms) for the lowest_latency objective when NO candidate carries a
# measured latency. With measurements present, an unmeasured candidate is scored at 1.5x the worst
# measured latency instead — never at a dollar denominator, which is a different unit entirely and
# made any new alias's objective ~1e6x larger than every measured one.
_UNMEASURED_LATENCY_PRIOR_MS = 30_000.0
_UNMEASURED_LATENCY_PRIOR_FACTOR = 1.5
# Pessimistic cost prior (USD) for the quality-per-dollar objective when a candidate carries no
# request cost (cost_usd <= 0). Dividing an unknown cost by _EPS made that candidate's objective
# ~1e9x larger than every priced one, so a missing price always won the argmax.
_UNPRICED_COST_PRIOR_USD = 1.0
_UNPRICED_COST_PRIOR_FACTOR = 1.5

# Presets whose objective is quality-per-dollar (cost in the denominator).
_COST_PRESETS = frozenset({"cost", "balanced", "max_savings", "maximum"})


@dataclass(frozen=True)
class RankedCandidate:
    alias: str
    role: str
    unit_cost: float
    cost_usd: float
    avg_latency_ms: float
    verifier_pass_rate: float
    request_count: int
    predicted_quality: float
    predicted_quality_adj: float
    objective: float
    cost_rank: float

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _cost_proxy_quality(cost_rank: float) -> float:
    """Prior used before an alias is sufficiently observed: cheaper aliases are assumed weaker,
    mirroring the heuristic's "priciest == strongest" stance. cost_rank in [0,1] (0 = cheapest,
    1 = priciest). Mapped into a moderate [0.45, 0.90] band so the prior never dominates a
    genuinely measured pass rate once the cold-start gate is cleared."""
    return round(0.45 + 0.45 * _clamp(cost_rank), 5)


def rank_models(
    candidates: list[dict[str, Any]],
    features: dict[str, float] | None,
    learned_score: float,
    preset: str,
    *,
    min_alias_requests: int = _DEFAULT_COLD_N,
) -> list[RankedCandidate]:
    """Rank candidates best-first for the given preset.

    candidates: dicts with {alias, unit_cost, cost_usd, avg_latency_ms, verifier_pass_rate,
    request_count, role}. `features` is accepted for parity with the engine/bandit signatures and
    future feature-aware scoring; the current objective is driven by learned_score (difficulty)
    plus the per-candidate cost/quality/latency. Returns [] when candidates is empty."""
    if not candidates:
        return []
    preset_name = str(preset or "balanced").strip().lower()
    w = _clamp(float(learned_score or 0.0))
    cold_n = max(0, int(min_alias_requests))

    # Cost rank in [0,1] over the distinct unit costs so the difficulty lift and the cost-proxy
    # prior are scale-free (deterministic: ties share a rank).
    unit_costs = sorted({float(c.get("unit_cost", 0.0) or 0.0) for c in candidates})
    span = (unit_costs[-1] - unit_costs[0]) if len(unit_costs) > 1 else 0.0

    def _cost_rank(unit_cost: float) -> float:
        if span <= 0:
            return 1.0
        return _clamp((unit_cost - unit_costs[0]) / span)

    # lowest_latency denominator for unmeasured candidates: pessimistic and in the SAME unit
    # (milliseconds). A candidate with no latency evidence must never win the quality-per-second
    # argmax on a unit mixup; it is scored as slower than every measured candidate, and with no
    # measurements anywhere all candidates share the prior so predicted quality decides.
    measured_latencies = [float(c.get("avg_latency_ms", 0.0) or 0.0) for c in candidates]
    measured_latencies = [value for value in measured_latencies if value > 0.0]
    latency_prior_ms = (
        max(measured_latencies) * _UNMEASURED_LATENCY_PRIOR_FACTOR
        if measured_latencies
        else _UNMEASURED_LATENCY_PRIOR_MS
    )

    # Same guard for the quality-per-dollar denominator: a candidate with no cost evidence is
    # scored as pricier than every priced candidate (parity when nothing is priced), never via a
    # fabricated near-zero denominator.
    priced_costs = [float(c.get("cost_usd", 0.0) or 0.0) for c in candidates]
    priced_costs = [value for value in priced_costs if value > 0.0]
    cost_prior_usd = (
        max(priced_costs) * _UNPRICED_COST_PRIOR_FACTOR if priced_costs else _UNPRICED_COST_PRIOR_USD
    )

    ranked: list[RankedCandidate] = []
    for cand in candidates:
        alias = str(cand.get("alias", ""))
        unit_cost = float(cand.get("unit_cost", 0.0) or 0.0)
        cost_usd = float(cand.get("cost_usd", 0.0) or 0.0)
        avg_latency_ms = float(cand.get("avg_latency_ms", 0.0) or 0.0)
        pass_rate = _clamp(float(cand.get("verifier_pass_rate", 0.0) or 0.0))
        request_count = int(cand.get("request_count", 0) or 0)
        role = str(cand.get("role", "mid"))
        cost_rank = _cost_rank(unit_cost)

        # Trust the measured pass rate only once the alias is sufficiently observed; otherwise
        # fall back to the cost-proxy prior (cold-start guard against under-observed arms).
        observed = request_count >= cold_n and pass_rate > 0.0
        predicted_quality = max(_MIN_QUALITY_FLOOR, pass_rate) if observed else _cost_proxy_quality(cost_rank)

        # Difficulty blend: as P(strong worth it) rises, up-weight stronger/pricier aliases. The
        # lift scales with the cost rank, so on hard prompts the priciest alias gains the most.
        difficulty_lift = cost_rank
        predicted_quality_adj = _clamp(predicted_quality * (1.0 - w) + w * difficulty_lift)

        if preset_name == "lowest_latency":
            # quality-per-second; an unmeasured latency (0) takes the pessimistic latency prior so
            # the argmax never mixes per-dollar and per-millisecond denominators.
            denom = avg_latency_ms if avg_latency_ms > 0 else latency_prior_ms
            objective = predicted_quality_adj / max(_EPS, denom)
        elif preset_name == "reliability_first":
            # Quality alone (ties broken toward lower cost in the sort key below).
            objective = predicted_quality_adj
        else:  # cost / balanced / max_savings / maximum / unknown -> quality-per-dollar
            denom = cost_usd if cost_usd > 0 else cost_prior_usd
            objective = predicted_quality_adj / max(_EPS, denom)

        ranked.append(
            RankedCandidate(
                alias=alias,
                role=role,
                unit_cost=round(unit_cost, 8),
                cost_usd=round(cost_usd, 8),
                avg_latency_ms=round(avg_latency_ms, 3),
                verifier_pass_rate=round(pass_rate, 5),
                request_count=request_count,
                predicted_quality=round(predicted_quality, 5),
                predicted_quality_adj=round(predicted_quality_adj, 5),
                objective=round(objective, 8),
                cost_rank=round(cost_rank, 5),
            )
        )

    # Best-first with deterministic tie-breaks: higher objective, then higher predicted quality,
    # then lower unit cost, then alias ascending. reliability_first already ties-break on quality;
    # the lower-unit-cost term then satisfies "ties broken by lower cost".
    ranked.sort(key=lambda r: (-r.objective, -r.predicted_quality_adj, r.unit_cost, r.alias))
    return ranked
