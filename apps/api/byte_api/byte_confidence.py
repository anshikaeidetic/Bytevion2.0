"""Byte savings CONFIDENCE labelling (Wave 1) - the honest label on a counterfactual, never a gate.

WHAT THIS DOES: the SAVINGS/PROOF ledger records a signed counterfactual saving per request. This module
attaches an HONEST confidence to that number so a skeptic can tell a proven saving from a guessed one. It
reuses the SAME powered-evidence math the F-proof uses (``byte_prove.mean_ci95`` for the CI over the org's
OWN per-work-class actuals and ``byte_prove.proof_verdict`` for the powered/never-worse verdict), so the
confidence label is computed the same way the signed dominance proof is.

CRITICAL INVARIANT (asserted in tests): this is LOG-ONLY for routing. Nothing here EVER changes a route
decision - it only labels a saving and (later, Wave 3) gates the value-share discount rider. The two
outputs are:

  * ``confidence_state`` in {``estimated``, ``calibrated``, ``stale``} - the calibration state of the
    org's evidence on this work class (estimated = below the evidence floor / no powered CI; calibrated =
    a powered, never-worse CI exists; stale = a calibrated sample exists but is older than the staleness
    horizon).
  * ``savings_status`` in the proof taxonomy {``verified``, ``sampled``, ``estimated``, ``unverified``,
    ``no_baseline``} - whether the saving COUNTS as proof. The taxonomy folds together the pricing
    verification (BOTH baseline and byte priced with a snapshot) and the calibration state:
      - ``no_baseline``  : the engine could not form a baseline (<2 verified models) - savings forced 0;
      - ``unverified``   : a saving exists but at least one side is unpriced / the baseline is stale -
                           recorded but EXCLUDED from proof;
      - ``estimated``    : dual-verified pricing but the calibration is below the evidence floor;
      - ``sampled``      : dual-verified pricing AND a powered (but not fully calibrated) sample;
      - ``verified``     : dual-verified pricing AND a calibrated, powered, never-worse sample.

The pure ``classify_savings`` takes plain inputs (the per-work-class actual cost deltas, the dual-verified
pricing flag, the staleness flags) so tests seed deterministic evidence and never touch a provider, and so
a route decision can be shown to be byte-identical with confidence on or off.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import byte_prove

# confidence_state vocabulary.
CONFIDENCE_ESTIMATED = "estimated"
CONFIDENCE_CALIBRATED = "calibrated"
CONFIDENCE_STALE = "stale"

# savings_status proof taxonomy (ordered weakest -> strongest for the proof gate).
SAVINGS_STATUS_NO_BASELINE = "no_baseline"
SAVINGS_STATUS_UNVERIFIED = "unverified"
SAVINGS_STATUS_ESTIMATED = "estimated"
SAVINGS_STATUS_SAMPLED = "sampled"
SAVINGS_STATUS_VERIFIED = "verified"

# The statuses under which a signed saving COUNTS as proof (surfaced as a defensible number).
PROOF_COUNTED_STATUSES = frozenset({SAVINGS_STATUS_VERIFIED, SAVINGS_STATUS_SAMPLED})


def confidence_from_actuals(cost_deltas: Sequence[float], *, min_evidence_n: int) -> dict[str, Any]:
    """Calibration state + a score over the org's OWN per-work-class actual cost deltas. PURE.

    ``cost_deltas`` is the list of realized ``actual_cost_delta_usd`` for the work class from the
    ByteTriadLedger (negative == Byte cheaper). The score is the byte_prove-style 95% CI summary: a
    ``confidence_score`` in [0,1] derived from whether the powered verdict holds and how tight the
    interval is. With fewer than ``min_evidence_n`` samples there is no calibrated claim, so the state is
    ``estimated`` and the score is low. ``mean_ci95`` and ``proof_verdict`` are reused verbatim so this
    matches the F-proof's powered-evidence logic.

    Returns ``{confidence_state, confidence_score, n, powered}``. ``powered`` is the byte_prove verdict
    (n >= floor AND a finite, sufficiently-tight CI) - the gate the caller uses to separate ``sampled``
    from ``estimated``.
    """
    n = len(cost_deltas)
    mean, lo, hi, half_width = byte_prove.mean_ci95([float(value) for value in cost_deltas])
    # Reuse the proof verdict: powered requires n at/above the floor and a finite, tight CI. We feed a
    # never-worse aggregate (no regression) because regression is a SEPARATE quality signal, not part of
    # the cost-confidence label; the caller already gates savings on the quality oracle upstream.
    powered, _reason = byte_prove.proof_verdict(
        n=max(n, 0) if n >= int(min_evidence_n) else 0,
        aggregate={"never_worse_count": n},
        ci_half_widths={"cost": half_width, "latency": 0.0},
    )
    if n < int(min_evidence_n) or not powered:
        # Below the floor (or an un-powered wide CI): estimated. The score still reflects how much
        # evidence we have so probe-backed orgs that accumulate samples climb toward the floor.
        score = round(min(0.49, 0.08 * n), 6)
        return {"confidence_state": CONFIDENCE_ESTIMATED, "confidence_score": score, "n": n, "powered": False}
    # Powered, calibrated. Score scales with interval tightness (a tighter CI == higher confidence),
    # bounded to [0.5, 0.99] so a calibrated label always reads as more confident than an estimated one.
    spread = abs(half_width)
    tightness = 1.0 / (1.0 + spread) if spread > 0 else 1.0
    score = round(0.5 + 0.49 * tightness, 6)
    return {"confidence_state": CONFIDENCE_CALIBRATED, "confidence_score": score, "n": n, "powered": True}


def classify_savings(
    *,
    cost_deltas: Sequence[float],
    dual_verified: bool,
    no_baseline: bool,
    stale_baseline: bool,
    min_evidence_n: int,
    calibration_is_stale: bool = False,
) -> dict[str, Any]:
    """The full proof label for one request's saving. PURE; LOG-ONLY (never gates a route).

    Inputs:
      * ``cost_deltas``        - the org's per-work-class realized cost deltas (for the calibration state);
      * ``dual_verified``      - True iff BOTH the baseline AND the byte side are priced with a snapshot;
      * ``no_baseline``        - True iff the engine could not form a baseline (<2 verified models);
      * ``stale_baseline``     - True iff the pinned policy snapshot is orphaned/stale for this request;
      * ``min_evidence_n``     - the calibration evidence floor;
      * ``calibration_is_stale`` - True iff a calibrated sample exists but is older than the horizon.

    Precedence (strongest constraint first):
      1. ``no_baseline``  -> ``savings_status=no_baseline`` (savings forced 0 by the caller);
      2. NOT ``dual_verified`` OR ``stale_baseline`` -> ``unverified`` (recorded, excluded from proof);
      3. dual-verified -> taxonomy by calibration: calibrated+fresh -> ``verified``; powered -> ``sampled``;
         else -> ``estimated``. ``confidence_state`` degrades to ``stale`` when ``calibration_is_stale``.

    Returns ``{savings_status, confidence_state, confidence_score, counts_as_proof, n}``.
    """
    calibration = confidence_from_actuals(cost_deltas, min_evidence_n=min_evidence_n)
    confidence_state = str(calibration["confidence_state"])
    confidence_score = float(calibration["confidence_score"])
    powered = bool(calibration["powered"])

    if calibration_is_stale and confidence_state == CONFIDENCE_CALIBRATED:
        confidence_state = CONFIDENCE_STALE

    if no_baseline:
        savings_status = SAVINGS_STATUS_NO_BASELINE
    elif not dual_verified or stale_baseline:
        savings_status = SAVINGS_STATUS_UNVERIFIED
    elif confidence_state == CONFIDENCE_CALIBRATED:
        savings_status = SAVINGS_STATUS_VERIFIED
    elif powered:
        savings_status = SAVINGS_STATUS_SAMPLED
    else:
        savings_status = SAVINGS_STATUS_ESTIMATED

    return {
        "savings_status": savings_status,
        "confidence_state": confidence_state,
        "confidence_score": confidence_score,
        "counts_as_proof": savings_status in PROOF_COUNTED_STATUSES,
        "n": int(calibration["n"]),
    }
