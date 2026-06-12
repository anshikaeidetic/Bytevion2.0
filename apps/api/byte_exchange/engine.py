"""Byte Exchange engine — composition as a calibrated market, not folklore.

With dozens of optimization actions stacked on the request path, the question "which actions run
on THIS request" must compose cleanly: no double counting, no fighting gates, and no static
hand-tuned scores that drift from reality. The Exchange treats composition as a market:

  * every action submits a BID — expected tokens saved, expected latency cost — exactly the
    action-router bid shape Byte already produces;
  * ``calibrate_bids`` reprices each bid from MEASURED per-(org, work-class, action) outcomes:
    once an action has enough samples, its expected tokens become the observed EWMA rather than
    the heuristic guess, and an action whose measured regressions exceed the cap is priced out
    entirely (regret-driven de-listing);
  * ``select_plan`` runs a deterministic budget-constrained selection (greedy by value density
    under a per-request latency budget, stable tie-break by key) so the same inputs always
    produce the same plan;
  * winning plans are MEMOIZED per (org, work-class, settings-version) so repeat work classes
    skip re-planning, with TTL + explicit invalidation on settings writes.

The triad estimator's projections enter as priors through the same bids, giving the stack ONE
projection path instead of two. Shadow mode computes and stamps the would-be plan next to the
legacy plan without acting. Pure functions + a bounded in-process memo; no DB here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

_PLAN_MEMO: dict[str, tuple[float, dict[str, Any]]] = {}
_PLAN_MEMO_CAP = 4096
_MIN_SAMPLES_FOR_CALIBRATION = 5
_REGRESSION_RATIO_CAP = 0.2
_OUTCOME_ALPHA = 0.25


@dataclass(frozen=True)
class ExchangePolicy:
    mode: str = "shadow"  # off | shadow | active
    org_enabled: bool = True
    plan_ttl_seconds: int = 300
    latency_budget_ms: int = 150

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "org_enabled": self.org_enabled,
            "plan_ttl_seconds": self.plan_ttl_seconds,
            "latency_budget_ms": self.latency_budget_ms,
        }


def calibrate_bids(
    bids: list[dict[str, Any]],
    outcomes: dict[str, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Reprice heuristic bids from measured outcomes. A bid keeps its heuristic expectation
    until its action has >= the sample floor for this work class; then the measured EWMA wins.
    Actions whose measured regression ratio exceeds the cap are de-listed (delisted=True), which
    the selector treats as do-not-activate. Never raises; unknown actions pass through."""
    calibrated: list[dict[str, Any]] = []
    for bid in bids or []:
        if not isinstance(bid, dict):
            continue
        next_bid = dict(bid)
        outcome = (outcomes or {}).get(str(bid.get("key") or ""))
        if isinstance(outcome, dict):
            samples = int(outcome.get("samples") or 0)
            if samples >= _MIN_SAMPLES_FOR_CALIBRATION:
                next_bid["expected_tokens"] = max(0, int(round(float(outcome.get("ewma_tokens_saved") or 0.0))))
                # Latency reprices only from real measurements: an EWMA never fed one
                # (samples_with_latency == 0) would overwrite the heuristic with EWMA(0)=0.
                if int(outcome.get("samples_with_latency") or 0) > 0:
                    next_bid["expected_latency_ms"] = max(0, int(round(float(outcome.get("ewma_latency_ms") or 0.0))))
                next_bid["calibration"] = "measured"
                regressions = int(outcome.get("regressions") or 0)
                if samples > 0 and (regressions / samples) > _REGRESSION_RATIO_CAP:
                    next_bid["delisted"] = True
                    next_bid["delist_reason"] = f"regression ratio {regressions}/{samples} above cap"
            else:
                next_bid["calibration"] = "heuristic_cold_start"
        else:
            next_bid["calibration"] = "heuristic"
        calibrated.append(next_bid)
    return calibrated


def select_plan(
    bids: list[dict[str, Any]],
    *,
    latency_budget_ms: int = 150,
) -> tuple[list[str], list[dict[str, str]]]:
    """Deterministic budget-constrained selection: bids ranked by value density (expected tokens
    per latency-ms, calibration-only bids carry zero density but also zero cost), greedily
    admitted while the cumulative latency budget holds. Stable tie-break by key. Returns
    (activated_keys, skipped[{key, reason}])."""
    activated: list[str] = []
    skipped: list[dict[str, str]] = []
    def density(bid: dict[str, Any]) -> float:
        tokens = max(0, int(bid.get("expected_tokens") or 0))
        latency = max(1, int(bid.get("expected_latency_ms") or 0))
        return tokens / latency
    ordered = sorted(
        [bid for bid in bids if isinstance(bid, dict) and bid.get("key")],
        key=lambda bid: (-density(bid), str(bid.get("key"))),
    )
    budget = max(0, int(latency_budget_ms))
    spent = 0
    for bid in ordered:
        key = str(bid.get("key"))
        if bid.get("delisted"):
            skipped.append({"key": key, "reason": str(bid.get("delist_reason") or "delisted by measured regressions")})
            continue
        cost = max(0, int(bid.get("expected_latency_ms") or 0))
        if bool(bid.get("calibration_only")):
            activated.append(key)  # calibration-only bids observe; they never spend the budget
            continue
        if spent + cost > budget and cost > 0:
            skipped.append({"key": key, "reason": f"latency budget exhausted ({spent}+{cost}>{budget}ms)"})
            continue
        spent += cost
        activated.append(key)
    return activated, skipped


def fold_outcome(
    current: dict[str, Any] | None,
    *,
    tokens_saved: int,
    latency_ms: int,
    regression: bool,
) -> dict[str, Any]:
    """Fold one realized outcome into the per-action aggregate (EWMA + counters).

    ``ewma_tokens_saved`` keeps its legacy floor-at-zero semantics for compatibility;
    ``ewma_tokens_saved_signed`` folds the raw signed value so a net-negative action stays visible.
    Latency folds only real (> 0) measurements — zero means "not measured", not "instant" — and
    ``samples_with_latency`` records whether the latency EWMA was ever fed one."""
    state = dict(current or {})
    samples = int(state.get("samples") or 0)
    samples_with_latency = int(state.get("samples_with_latency") or 0)
    prev_tokens = float(state.get("ewma_tokens_saved") or 0.0)
    prev_signed = float(state.get("ewma_tokens_saved_signed") or 0.0)
    prev_latency = float(state.get("ewma_latency_ms") or 0.0)
    if samples <= 0:
        next_tokens = float(max(0, tokens_saved))
        next_signed = float(tokens_saved)
    else:
        next_tokens = (1.0 - _OUTCOME_ALPHA) * prev_tokens + _OUTCOME_ALPHA * max(0, tokens_saved)
        next_signed = (1.0 - _OUTCOME_ALPHA) * prev_signed + _OUTCOME_ALPHA * float(tokens_saved)
    next_latency = prev_latency
    if latency_ms > 0:
        next_latency = (
            float(latency_ms)
            if samples_with_latency <= 0
            else (1.0 - _OUTCOME_ALPHA) * prev_latency + _OUTCOME_ALPHA * float(latency_ms)
        )
        samples_with_latency += 1
    return {
        "samples": samples + 1,
        "samples_with_latency": samples_with_latency,
        "ewma_tokens_saved": round(next_tokens, 4),
        "ewma_tokens_saved_signed": round(next_signed, 4),
        "ewma_latency_ms": round(next_latency, 4),
        "regressions": int(state.get("regressions") or 0) + (1 if regression else 0),
    }


def _memo_key(org_id: int, work_class_hash: str, settings_version: int) -> str:
    return f"{int(org_id)}:{work_class_hash}:{int(settings_version)}"


def plan_memo_get(org_id: int, work_class_hash: str, settings_version: int, *, now: float | None = None) -> dict[str, Any] | None:
    if not work_class_hash:
        return None
    entry = _PLAN_MEMO.get(_memo_key(org_id, work_class_hash, settings_version))
    if entry is None:
        return None
    expires, plan = entry
    if (now if now is not None else time.monotonic()) >= expires:
        _PLAN_MEMO.pop(_memo_key(org_id, work_class_hash, settings_version), None)
        return None
    return dict(plan)


def plan_memo_put(
    org_id: int,
    work_class_hash: str,
    settings_version: int,
    plan: dict[str, Any],
    *,
    ttl_seconds: int = 300,
    now: float | None = None,
) -> None:
    if not work_class_hash or int(ttl_seconds) <= 0:
        return  # ttl <= 0 disables memoization entirely
    if len(_PLAN_MEMO) >= _PLAN_MEMO_CAP:
        _PLAN_MEMO.pop(next(iter(_PLAN_MEMO)), None)
    base = now if now is not None else time.monotonic()
    _PLAN_MEMO[_memo_key(org_id, work_class_hash, settings_version)] = (base + int(ttl_seconds), dict(plan))


def reset_plan_memo() -> None:
    _PLAN_MEMO.clear()
