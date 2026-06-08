"""Byte versioned org-constrained BASELINE engine (Wave 1, savings = proof). ``engine`` holds the PURE
counterfactual mixture math (it imports NO ORM); the DB-bound derive/lookup orchestration lives in
services.py and feeds the engine plain dicts."""

from .engine import (
    CONFIDENCE_CALIBRATED,
    CONFIDENCE_COLD,
    CONFIDENCE_ESTIMATED,
    SAVINGS_STATUS_NO_BASELINE,
    SAVINGS_STATUS_UNVERIFIED,
    baseline_staleness,
    degenerate_mixture,
    mixture_counterfactual_cost,
    route_mixture_from_counts,
)

__all__ = [
    "CONFIDENCE_CALIBRATED",
    "CONFIDENCE_COLD",
    "CONFIDENCE_ESTIMATED",
    "SAVINGS_STATUS_NO_BASELINE",
    "SAVINGS_STATUS_UNVERIFIED",
    "baseline_staleness",
    "degenerate_mixture",
    "mixture_counterfactual_cost",
    "route_mixture_from_counts",
]
