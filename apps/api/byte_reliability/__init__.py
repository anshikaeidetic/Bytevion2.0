"""Byte Reliability Engine public surface: preflight failure prediction, attention-sink fit planning, prevented-cost telemetry."""

from .engine import (
    SALIENCE_RE,
    FailureRisk,
    FitPlan,
    fit_plan,
    predict_failure,
    prevented_cost_tokens,
)

__all__ = [
    "SALIENCE_RE",
    "FailureRisk",
    "FitPlan",
    "fit_plan",
    "predict_failure",
    "prevented_cost_tokens",
]
