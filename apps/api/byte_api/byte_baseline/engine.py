"""Byte versioned org-constrained BASELINE engine (Wave 1) - the PURE counterfactual math.

WHAT THIS COMPUTES (read before trusting a savings number): the SAVINGS/PROOF ledger needs a Direct
Counterfactual - "what the org would have paid WITHOUT Byte" - that is HONEST and un-gameable. The honest
answer is NOT a fictional cheaper model; it is the org's OWN incumbent behaviour. So the baseline for a
work class is a MIXTURE over the org's own enabled+verified aliases:

    Direct Counterfactual = sum_r  P(r | work_class_hash, policy_version) * billing_quote_for_alias(r)

where ``P(r)`` is the EMPIRICAL route frequency the org exhibited on that work class, measured ONLY over
the incumbent/precision lane (never Byte's efficiency routes - else an org games its own baseline down by
letting Byte route cheap), and each route's price is PINNED to the snapshot frozen into the policy
version (never a live price). A single-provider org therefore has a degenerate mixture on its one model,
so its routing savings is ~0 - exactly the leak-proof guarantee.

This module is PURE: it imports NO ORM. The DB-bound orchestration (read ``enabled_model_candidates`` +
``ByteRouterDecision`` history, persist a version, look a version up) lives in ``services.py`` and feeds
this module plain dicts. The functions here:

  * ``route_mixture_from_counts``  -> the empirical P(r) over the incumbent lane, with the min-evidence /
    cold-start / <2-model rules applied, returning the frozen route set + a confidence label;
  * ``mixture_counterfactual_cost`` -> the Direct Counterfactual given a frozen route set + per-route
    quotes (the same ``billing_quote_for_alias`` shape services.py already uses);
  * ``baseline_staleness`` -> whether a pinned snapshot set is stale vs the live snapshots (mints a NEW
    version forward-only, never retroactive).

Confidence states (the baseline-side label; the request-side savings_status taxonomy lives in
``byte_confidence``):
  * ``cold``       - no usable history (degenerate P(r)=1 on the single priciest model);
  * ``estimated``  - a real mixture but below the calibration evidence floor;
  * ``calibrated`` - a real mixture at/above the floor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Baseline-side confidence labels (distinct from the request savings_status taxonomy).
CONFIDENCE_COLD = "cold"
CONFIDENCE_ESTIMATED = "estimated"
CONFIDENCE_CALIBRATED = "calibrated"

# savings_status values the baseline engine can force regardless of pricing verification.
SAVINGS_STATUS_NO_BASELINE = "no_baseline"
SAVINGS_STATUS_UNVERIFIED = "unverified"


def _round_prob(value: float) -> float:
    """Round a probability to 6 places (stable persistence + reproducible reconstruction)."""
    return round(float(value), 6)


def degenerate_mixture(*, alias: str, price_snapshot_id: str, confidence_state: str = CONFIDENCE_COLD) -> dict[str, Any]:
    """The cold-start mixture: P(r)=1 on a single alias. PURE.

    Used when the org has no usable incumbent history (cold start): the honest baseline is the single
    PRICIEST enabled+verified model the org could have used, with all probability on it. ``evidence_n`` is
    0 because the degenerate choice rests on the current candidate set, not observed routing.
    """
    return {
        "routes": [{"alias": str(alias), "route_probability": 1.0, "price_snapshot_id": str(price_snapshot_id or ""), "evidence_n": 0}],
        "confidence_state": str(confidence_state),
        "total_evidence_n": 0,
    }


def route_mixture_from_counts(
    *,
    candidate_aliases: Sequence[Mapping[str, Any]],
    incumbent_counts: Mapping[str, int],
    min_evidence_n: int,
    priciest_alias: str,
    priciest_snapshot_id: str,
) -> dict[str, Any]:
    """Build the frozen route mixture P(r) for ONE work class. PURE.

    ``candidate_aliases`` is the org's enabled+verified candidate set (one mapping per alias with
    ``alias`` + ``price_snapshot_id``) - the ONLY aliases a route may reference (org-constrained). The
    route set is clamped to this set, so a stale historical alias the org has since removed can never
    appear. ``incumbent_counts`` maps alias -> observed count on the INCUMBENT/precision lane for this
    work class (Byte's efficiency routes are excluded by the caller, anti-gaming).

    Rules (the leak-proof guarantees):
      * <2 candidate aliases: there is no second model to route to, so a routing counterfactual is
        meaningless. Returns ``confidence_state=cold`` with ``no_baseline=True`` and a degenerate mixture
        on the priciest (so same-model savings still has a quote, but routing savings is forced 0 / the
        caller marks ``savings_status=no_baseline``).
      * Total incumbent evidence below ``min_evidence_n``: COLD start - degenerate P(r)=1 on the single
        priciest enabled+verified model (``confidence_state=cold``).
      * Otherwise: empirical P(r) = count / total over the candidate-clamped incumbent counts, with any
        zero-count candidate dropped. ``confidence_state=calibrated``.

    Returns ``{routes, confidence_state, total_evidence_n, no_baseline}`` where ``routes`` is a list of
    ``{alias, route_probability, price_snapshot_id, evidence_n}`` summing to 1.0 (within rounding).
    """
    snapshot_by_alias = {str(item.get("alias")): str(item.get("price_snapshot_id") or "") for item in candidate_aliases}
    candidate_set = set(snapshot_by_alias)

    if len(candidate_set) < 2:
        out = degenerate_mixture(alias=str(priciest_alias), price_snapshot_id=str(priciest_snapshot_id), confidence_state=CONFIDENCE_COLD)
        out["no_baseline"] = True
        return out

    # Clamp the observed counts to the current candidate set (org-constrained, drop removed aliases).
    clamped = {alias: int(count) for alias, count in incumbent_counts.items() if alias in candidate_set and int(count) > 0}
    total = sum(clamped.values())
    if total < int(min_evidence_n) or not clamped:
        out = degenerate_mixture(alias=str(priciest_alias), price_snapshot_id=str(priciest_snapshot_id), confidence_state=CONFIDENCE_COLD)
        out["no_baseline"] = False
        return out

    routes: list[dict[str, Any]] = []
    for alias, count in sorted(clamped.items(), key=lambda kv: (-kv[1], kv[0])):
        routes.append({
            "alias": str(alias),
            "route_probability": _round_prob(count / total),
            "price_snapshot_id": snapshot_by_alias.get(alias, ""),
            "evidence_n": int(count),
        })
    # Renormalize defensively so the persisted probabilities sum to exactly 1.0 after rounding.
    prob_sum = sum(route["route_probability"] for route in routes)
    if prob_sum > 0 and abs(prob_sum - 1.0) > 1e-9:
        for route in routes:
            route["route_probability"] = _round_prob(route["route_probability"] / prob_sum)
    return {"routes": routes, "confidence_state": CONFIDENCE_CALIBRATED, "total_evidence_n": total, "no_baseline": False}


def mixture_counterfactual_cost(routes: Sequence[Mapping[str, Any]], quotes_by_alias: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The Direct Counterfactual cost for a request: sum_r P(r) * quote(r). PURE.

    ``routes`` is a frozen route set (each ``{alias, route_probability, ...}``); ``quotes_by_alias`` maps
    each route's alias to its ``billing_quote_for_alias`` result for THIS request's token counts (cost +
    pricing_status + price_snapshot_id). The mixture cost is the probability-weighted sum of the per-route
    costs. ``verified`` is True only when EVERY route in the (probability-bearing) mixture is verified with
    a snapshot - a partially-priced baseline cannot back a proof. ``pricing_status`` is ``verified`` then,
    else ``pending``; ``price_snapshot_id`` echoes the single route's snapshot when the mixture is
    degenerate (so a same-model baseline keeps a concrete provenance) and "" for a true blend.
    """
    cost = 0.0
    all_verified = True
    contributing = 0
    last_snapshot = ""
    for route in routes:
        prob = float(route.get("route_probability") or 0.0)
        if prob <= 0.0:
            continue
        contributing += 1
        quote = quotes_by_alias.get(str(route.get("alias")), {})
        cost += prob * float(quote.get("cost_usd") or 0.0)
        verified = str(quote.get("pricing_status")) == "verified" and bool(quote.get("price_snapshot_id"))
        all_verified = all_verified and verified
        last_snapshot = str(quote.get("price_snapshot_id") or "")
    if contributing == 0:
        return {"cost_usd": 0.0, "verified": False, "pricing_status": "pending", "price_snapshot_id": ""}
    return {
        "cost_usd": cost,
        "verified": bool(all_verified),
        "pricing_status": "verified" if all_verified else "pending",
        "price_snapshot_id": last_snapshot if contributing == 1 else "",
    }


def baseline_staleness(frozen_snapshot_ids: Sequence[str], live_snapshot_ids: Sequence[str]) -> bool:
    """True when the live per-route snapshots no longer match the version's frozen set (PURE).

    A reprice/disable/removal changes the live snapshot id for a route (or drops it). When the live set
    diverges from the frozen set the version is STALE and the caller mints a NEW version forward-only;
    the orphaned historical rows keep their pinned snapshot and are labelled ``unverified(stale_baseline)``
    rather than rewritten. Order-insensitive; empties on either side count as a mismatch only when the
    other side is non-empty.
    """
    frozen = {str(item) for item in frozen_snapshot_ids if str(item)}
    live = {str(item) for item in live_snapshot_ids if str(item)}
    return frozen != live
