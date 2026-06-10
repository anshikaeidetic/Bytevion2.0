"""Byte cost+quality PROOF (F-proof, the PROVE half) over an org's OWN tasks.

WHAT THIS PROVES (read before trusting a number): ``prove`` runs a set of the
org's own prompts through BOTH lanes -- a DIRECT lane (every Byte optimization
off) and the Byte-OPTIMIZED lane -- using the SAME production substrate the
dominance benchmark uses: ``dominance_benchmark._run_sample`` -> the real
``execute_chat`` on each lane, then the real ``evaluate_answer_quality``
(content-dispatched deterministic verifier + quality gate). It then aggregates a
cost/latency reduction with a sample size ``n`` and 95% confidence intervals, and
REFUSES a ``passed=true`` headline when ``n`` is below a floor or an interval is
too wide. The signed envelope proves the INTEGRITY of Byte's OWN measurement on
the user's OWN distribution -- it is NOT provider-countersigned ground truth, and
the quality verdict is the verifier's STATE (``held`` / ``review`` /
``unverified``), never a fabricated number or p-value.

HONESTY GUARDRAILS (in code, not just prose):
  * Quality is the verifier's verdict STATE only. The proof carries ``held`` /
    ``review`` / ``unverified`` per task; it never emits an accuracy percentage or
    a significance figure as the quality signal.
  * Every aggregate is reported WITH ``n`` and a 95% CI. A small-``n`` or
    wide-CI run cannot claim ``passed=true``; the honest ``refusal_reason`` says
    why (statistical power, not a silent pass).
  * ``never_worse_count`` is the count of tasks whose per-task
    ``byte_dominance_status`` is anything other than ``regressed`` -- the same
    never-worse oracle the rest of the product uses.
  * The proof is signed with the per-org key via ``byte_attest.sign_for_org`` so a
    skeptic verifies it OFFLINE with no Byte server (integrity), exactly like the
    receipts checkpoint.

PROOF ENVELOPE: the backend emits a ``byte_attest`` envelope (schema
``byte.proof.v1``) whose ``payload`` is the shape below; the CLI verifies it with
the same offline verifier it uses for receipts/plans and renders the payload.

    payload = {
        "schema_version", "generated_at", "suite_source" ("suite"|"history"),
        "n", "samples_per_task",
        "tasks": [{
            "prompt_hash",
            "direct": {"cost_usd", "latency_ms", "quality_state"},
            "byte":   {"cost_usd", "latency_ms", "quality_state"},
            "dominance_status",
        }],
        "aggregate": {
            "cost_reduction_pct", "latency_reduction_pct",
            "never_worse_count", "dominance_pass_rate", "quality_held_count",
        },
        "ci": {
            "cost_reduction_pct_ci95": [lo, hi],
            "latency_reduction_pct_ci95": [lo, hi],
        },
        "passed",          # false when n below the floor or a CI is too wide
        "refusal_reason",  # "" when passed, else a stable machine code + detail
    }

The module is structured so the per-task lane execution is a single injectable
callable (``run_lane_sample``); the aggregate + CI + verdict math is PURE and
operates on the ``dominance_benchmark._measured_sample`` shape, so the tests seed
deterministic samples and never touch a real provider.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_attest
from .byte_utils import QUALITY_GATE_PASS_STATES, normalize_quality_gate_state
from .models import ByteChatMessage, ByteChatSession

# On-the-wire contract version the CLI verifier keys off. Bump (and branch the CLI)
# only on an incompatible payload-shape change so old proofs keep verifying.
PROOF_SCHEMA_VERSION = "byte.proof.v1"

# The minimum number of paired tasks below which a ``passed=true`` headline is
# DISHONEST (too little statistical power to claim a dominance proof on the org's
# distribution). At or above the floor a wide CI can still refuse.
MIN_PROOF_N = 5

# A 95% CI whose half-width on the cost OR latency reduction exceeds this many
# percentage points is too wide to back a ``passed=true`` claim -- the point
# estimate is not separable from "no change" with the evidence on hand.
MAX_CI_HALF_WIDTH_PCT = 25.0

# Hard cap on the number of tasks proven synchronously in one request. Each task is
# real provider calls on BOTH lanes (slow + costs spend), so the endpoint runs
# synchronously only up to this many and rejects a larger ask with a clear error.
# Documented on the endpoint; raise only alongside an async/background path.
MAX_SYNC_TASKS = 25

# Cap on samples_per_task: each replicate is another paired pair of real calls.
MAX_SAMPLES_PER_TASK = 3

# Quality-state vocabulary the proof emits (verifier STATES only, never a number).
QUALITY_STATE_HELD = "held"
QUALITY_STATE_REVIEW = "review"
QUALITY_STATE_UNVERIFIED = "unverified"

# Two-sided t critical values at 95% confidence, indexed by degrees of freedom
# (n-1). Embedded so the module stays dependency-light (no scipy); df beyond the
# table asymptotes to the normal 1.96. df 0 is undefined (handled before lookup).
_T95: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}
_T95_ASYMPTOTE = 1.96


# The lane runner the endpoint injects. It executes ONE task on both lanes and
# returns a ``dominance_benchmark._measured_sample``-shaped dict (``error`` flag,
# ``direct_cost`` / ``byte_cost`` / ``direct_latency`` / ``byte_latency``,
# ``dominance``, and an ``accuracy`` dict carrying ``quality_state`` /
# ``direct_verifier_state``). Defaulting to the real harness keeps production on the
# production verifier; tests pass a deterministic stub so no provider is called.
LaneRunner = Callable[..., Awaitable[dict[str, Any]]]


def prompt_hash(prompt: str) -> str:
    """Stable sha256-hex of a prompt -- the per-task id surfaced in the proof.

    The raw prompt text is the org's own (often sensitive) input, so the proof
    carries only its hash; a holder who has the prompt can recompute and match it.
    """
    return hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()


def map_quality_state(verifier_state: str) -> str:
    """Collapse a verifier verdict STATE into the proof vocabulary.

    The production verifier emits ``quality_held`` / ``quality_improved`` /
    ``passed_verification`` (a pass), ``review`` (usable, needs review), or a
    non-pass (``failed_guard`` / ``failed_verification`` / ``not_measured``). The
    proof reports only ``held`` / ``review`` / ``unverified`` -- the verdict, never
    a number. A pass maps to ``held``; an explicit review maps to ``review``;
    anything else (including not-measured) maps to ``unverified`` so a non-certified
    answer is never dressed up as held.
    """
    state = normalize_quality_gate_state(verifier_state)
    if state in QUALITY_GATE_PASS_STATES:
        return QUALITY_STATE_HELD
    if state == QUALITY_STATE_REVIEW:
        return QUALITY_STATE_REVIEW
    return QUALITY_STATE_UNVERIFIED


def _reduction_pct(direct_value: float, byte_value: float) -> float:
    """Percent reduction of ``byte`` vs ``direct`` (positive == Byte cheaper/faster).

    Mirrors ``dominance_benchmark._safe_reduction_pct``: a non-positive baseline
    yields 0.0 (no claim possible), so a free/zero-cost direct lane never produces a
    fabricated reduction.
    """
    return 0.0 if direct_value <= 0 else round(((direct_value - byte_value) / direct_value) * 100.0, 4)


def _t95(df: int) -> float:
    """Two-sided 95% t critical value for ``df`` degrees of freedom."""
    if df <= 0:
        return float("inf")
    if df in _T95:
        return _T95[df]
    return _T95_ASYMPTOTE


def mean_ci95(values: Sequence[float]) -> tuple[float, float, float, float]:
    """Sample mean + two-sided 95% CI via Student-t. Returns ``(mean, lo, hi, half_width)``.

    PURE. ``n < 2`` has no estimable spread, so the half-width is ``inf`` and the
    interval spans ``(-inf, inf)`` -- an honest "no statistical power" signal the
    verdict logic turns into a refusal rather than a false-precision point claim.
    """
    n = len(values)
    if n == 0:
        return 0.0, float("-inf"), float("inf"), float("inf")
    mean = sum(values) / n
    if n < 2:
        return round(mean, 4), float("-inf"), float("inf"), float("inf")
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    std_error = math.sqrt(variance / n)
    half_width = _t95(n - 1) * std_error
    return round(mean, 4), round(mean - half_width, 4), round(mean + half_width, 4), round(half_width, 4)


def _task_proof_row(prompt: str, sample: dict[str, Any]) -> dict[str, Any]:
    """Render ONE measured sample into the proof's per-task shape.

    ``sample`` is the ``dominance_benchmark._measured_sample`` dict. The byte lane's
    REAL verifier verdict (``accuracy.quality_state``) and the direct lane's
    (``accuracy.direct_verifier_state``) are mapped into the proof vocabulary; the
    per-task ``dominance_status`` is the never-worse oracle's verdict for the pair.
    """
    accuracy = sample.get("accuracy") if isinstance(sample.get("accuracy"), dict) else {}
    byte_state = map_quality_state(str(accuracy.get("quality_state") or ""))
    direct_state = map_quality_state(str(accuracy.get("direct_verifier_state") or ""))
    return {
        "prompt_hash": prompt_hash(prompt),
        "direct": {
            "cost_usd": round(float(sample.get("direct_cost") or 0.0), 8),
            "latency_ms": int(sample.get("direct_latency") or 0),
            "quality_state": direct_state,
        },
        "byte": {
            "cost_usd": round(float(sample.get("byte_cost") or 0.0), 8),
            "latency_ms": int(sample.get("byte_latency") or 0),
            "quality_state": byte_state,
        },
        "dominance_status": str(sample.get("dominance") or "neutral"),
    }


def aggregate_proof(tasks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the per-task proof rows into the ``aggregate`` + ``ci`` blocks. PURE.

    ``cost_reduction_pct`` / ``latency_reduction_pct`` are the means of the per-task
    reductions (so each task weighs equally regardless of its absolute size). The
    95% CIs are Student-t over those same per-task arrays. ``never_worse_count`` is
    the number of tasks NOT ``regressed``; ``dominance_pass_rate`` is the fraction
    that are ``dominant``; ``quality_held_count`` is the number whose byte verdict is
    ``held``.
    """
    cost_reductions = [_reduction_pct(float(row["direct"]["cost_usd"]), float(row["byte"]["cost_usd"])) for row in tasks]
    latency_reductions = [_reduction_pct(float(row["direct"]["latency_ms"]), float(row["byte"]["latency_ms"])) for row in tasks]
    cost_mean, cost_lo, cost_hi, cost_hw = mean_ci95(cost_reductions)
    lat_mean, lat_lo, lat_hi, lat_hw = mean_ci95(latency_reductions)
    n = len(tasks)
    never_worse = sum(1 for row in tasks if str(row.get("dominance_status")) != "regressed")
    dominant = sum(1 for row in tasks if str(row.get("dominance_status")) == "dominant")
    quality_held = sum(1 for row in tasks if str(row["byte"]["quality_state"]) == QUALITY_STATE_HELD)
    return {
        "aggregate": {
            "cost_reduction_pct": cost_mean,
            "latency_reduction_pct": lat_mean,
            "never_worse_count": never_worse,
            "dominance_pass_rate": round(dominant / n, 4) if n else 0.0,
            "quality_held_count": quality_held,
        },
        "ci": {
            "cost_reduction_pct_ci95": [cost_lo, cost_hi],
            "latency_reduction_pct_ci95": [lat_lo, lat_hi],
        },
        "_ci_half_widths": {"cost": cost_hw, "latency": lat_hw},
    }


def proof_verdict(*, n: int, aggregate: dict[str, Any], ci_half_widths: dict[str, Any]) -> tuple[bool, str]:
    """Decide ``passed`` + ``refusal_reason`` HONESTLY. PURE.

    Refuses (``passed=false``) when:
      * ``n`` is below ``MIN_PROOF_N`` -- too little power for a dominance claim;
      * a 95% CI half-width (cost OR latency) exceeds ``MAX_CI_HALF_WIDTH_PCT`` --
        the estimate is not separable from "no change";
      * any task REGRESSED on the never-worse oracle -- the proof cannot claim
        never-worse when a paired task was worse.
    Only when none of those trip is ``passed=true`` (an honest, powered, never-worse
    result). The reason is a stable machine code plus a short human detail.
    """
    if n < MIN_PROOF_N:
        return False, f"BYTE_PROOF_N_BELOW_FLOOR: n={n} < min {MIN_PROOF_N}"
    cost_hw = float(ci_half_widths.get("cost") or 0.0)
    lat_hw = float(ci_half_widths.get("latency") or 0.0)
    if not math.isfinite(cost_hw) or not math.isfinite(lat_hw):
        return False, "BYTE_PROOF_CI_UNDEFINED: confidence interval has no estimable spread"
    if cost_hw > MAX_CI_HALF_WIDTH_PCT or lat_hw > MAX_CI_HALF_WIDTH_PCT:
        return False, (
            f"BYTE_PROOF_CI_TOO_WIDE: half-width cost={cost_hw} latency={lat_hw} > {MAX_CI_HALF_WIDTH_PCT}"
        )
    if int(aggregate.get("never_worse_count") or 0) < n:
        regressed = n - int(aggregate.get("never_worse_count") or 0)
        return False, f"BYTE_PROOF_REGRESSION: {regressed} of {n} tasks regressed (not never-worse)"
    return True, ""


def build_proof_payload(
    *,
    suite_source: str,
    samples_per_task: int,
    task_rows: Sequence[dict[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    """Assemble the proof PAYLOAD (the thing ``byte_attest`` signs). PURE.

    ``task_rows`` are the per-task proof rows from ``_task_proof_row``. The
    aggregate + CI are computed here, the honest verdict is applied, and the
    internal ``_ci_half_widths`` scratch key is dropped from the signed payload (it
    drives the verdict but is not part of the contract).
    """
    n = len(task_rows)
    agg = aggregate_proof(task_rows)
    half_widths = agg.pop("_ci_half_widths")
    passed, refusal_reason = proof_verdict(n=n, aggregate=agg["aggregate"], ci_half_widths=half_widths)
    return {
        "schema_version": PROOF_SCHEMA_VERSION,
        "generated_at": str(generated_at),
        "suite_source": str(suite_source),
        "n": n,
        "samples_per_task": int(samples_per_task),
        "tasks": list(task_rows),
        "aggregate": agg["aggregate"],
        "ci": agg["ci"],
        "passed": bool(passed),
        "refusal_reason": refusal_reason,
    }


async def recent_user_prompts(session: AsyncSession, org_id: int, *, limit: int) -> list[str]:
    """The org's ``limit`` most recent distinct user prompts, newest first.

    Joins ``ByteChatMessage`` to ``ByteChatSession`` (the only org scoping the
    message table has) and filters to ``role == 'user'``, ordered by
    ``created_at desc, id desc`` for a deterministic, reproducible sample. Blank
    prompts and exact duplicates are dropped so a proof of N tasks is N distinct
    prompts (a repeated prompt would understate ``n``'s diversity).
    """
    rows = await session.execute(
        select(ByteChatMessage.content, ByteChatMessage.created_at, ByteChatMessage.id)
        .join(ByteChatSession, ByteChatSession.id == ByteChatMessage.session_id)
        .where(ByteChatSession.org_id == org_id)
        .where(ByteChatMessage.role == "user")
        .order_by(ByteChatMessage.created_at.desc(), ByteChatMessage.id.desc())
        .limit(max(1, int(limit)) * 4)
    )
    prompts: list[str] = []
    seen: set[str] = set()
    for content, _created_at, _row_id in rows:
        text = str(content or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        prompts.append(text)
        if len(prompts) >= int(limit):
            break
    return prompts


def _resolve_suite(*, suite: Sequence[str] | None, history_prompts: Sequence[str] | None) -> tuple[list[str], str]:
    """Resolve the proof's prompt set + ``suite_source``.

    An explicit ``suite`` wins (``suite_source='suite'``); otherwise the sampled
    ``history_prompts`` are used (``suite_source='history'``). Blank prompts are
    stripped. Raises ``ValueError`` when neither yields a usable prompt so the
    endpoint returns a 400 rather than signing an empty proof.
    """
    explicit = [str(item).strip() for item in (suite or []) if str(item).strip()]
    if explicit:
        return explicit, "suite"
    sampled = [str(item).strip() for item in (history_prompts or []) if str(item).strip()]
    if sampled:
        return sampled, "history"
    raise ValueError("prove found no prompts to run: pass --suite <file> with your tasks, or build chat-session history first (--from-history replays recorded chat/agent prompts, not gateway API calls)")


async def _resolve_lane_context(session: AsyncSession, org_id: int) -> dict[str, Any]:
    """Resolve the production DIRECT/BYTE lane aliases + overrides for the default runner.

    Mirrors the dominance benchmark's lane setup: the DIRECT lane is the org's enabled
    baseline alias with every optimization off; the BYTE lane is the auto router (when a
    multi-model pair is ready) or the same alias with optimizations on. Raises
    ``LookupError`` when no priced model is connected -- the endpoint maps that to a 400
    setup refusal. Imported lazily so the pure helpers never pull the services graph.
    """
    from . import dominance_benchmark
    from .services import AUTO_ROUTER_SELECTOR

    class _SuitePayload:
        model = None

    pair, requested_alias = await dominance_benchmark._requested_alias(session, org_id, _SuitePayload())
    cache_mode = "hybrid"
    return {
        "direct_alias": requested_alias,
        "benchmark_model": AUTO_ROUTER_SELECTOR if pair.get("ready") else requested_alias.alias,
        "direct_overrides": dominance_benchmark._direct_overrides(cache_mode),
        "optimized_overrides": dominance_benchmark._optimized_overrides(not pair.get("ready"), "balanced", cache_mode),
    }


async def _default_lane_runner(
    session: AsyncSession,
    org_id: int,
    *,
    prompt: str,
    direct_alias: Any,
    benchmark_model: str,
    direct_overrides: Any,
    optimized_overrides: Any,
) -> dict[str, Any]:
    """Run one task on both lanes through the REAL dominance harness.

    Thin async adapter over ``dominance_benchmark._run_sample`` -- the exact dual-lane
    ``execute_chat`` + ``evaluate_answer_quality`` path the benchmark uses, so the
    proof is on the production verifier and not a proxy. Imported lazily so the pure
    aggregate/CI helpers (and their tests) never pull the heavy services graph.
    """
    from . import dominance_benchmark

    return await dominance_benchmark._run_sample(
        session,
        org_id,
        prompt=prompt,
        direct_alias=direct_alias,
        benchmark_model=benchmark_model,
        metadata={"benchmark_family": "byte_prove", "benchmark_preset": "balanced"},
        direct_overrides=direct_overrides,
        optimized_overrides=optimized_overrides,
    )


async def run_proof(
    session: AsyncSession,
    org_id: int,
    *,
    suite: Sequence[str] | None = None,
    from_history_n: int | None = None,
    samples_per_task: int = 1,
    generated_at: str,
    lane_runner: LaneRunner | None = None,
) -> dict[str, Any]:
    """Build a signed cost+quality proof on the org's OWN tasks. Returns the envelope.

    Resolves the prompt set (explicit ``suite`` or the ``from_history_n`` most recent
    user prompts), runs each prompt through BOTH lanes ``samples_per_task`` times via
    the production dominance harness (or an injected ``lane_runner`` in tests),
    aggregates a cost/latency reduction with ``n`` + 95% CIs, applies the honest
    pass/refuse verdict, and signs the payload with the per-org key.

    Lane selection mirrors the benchmark: the DIRECT lane runs the org's enabled
    baseline alias with every optimization off; the BYTE lane runs the auto router
    (when a multi-model pair is ready) or the same alias with optimizations on. A
    sample whose either lane errors (e.g. no provider connected) is skipped; if NO
    task produces a usable measurement the proof is signed with ``n=0`` and an honest
    setup refusal rather than a fabricated win.
    """
    if from_history_n is not None and not suite:
        history = await recent_user_prompts(session, org_id, limit=int(from_history_n))
    else:
        history = []
    prompts, suite_source = _resolve_suite(suite=suite, history_prompts=history)
    samples_per_task = max(1, min(int(samples_per_task or 1), MAX_SAMPLES_PER_TASK))

    # Resolve the production lane context (aliases + overrides) ONLY for the real default
    # runner; a LookupError here == no priced model connected, which the endpoint surfaces
    # as a setup refusal, mirroring the benchmark. An injected runner is self-contained
    # (it ignores the lane kwargs), so the alias resolution is skipped for it -- a pure-suite
    # or seeded-sample proof never needs a configured model.
    runner = lane_runner or _default_lane_runner
    lane_context = {} if lane_runner is not None else await _resolve_lane_context(session, org_id)

    task_rows: list[dict[str, Any]] = []
    for prompt in prompts:
        # Average the replicate pairs into one measured sample per task so each task
        # contributes a single paired observation to the per-task CI arrays.
        replicate_samples: list[dict[str, Any]] = []
        for _ in range(samples_per_task):
            sample = await runner(session, org_id, prompt=prompt, **lane_context)
            if not isinstance(sample, dict) or sample.get("error"):
                continue
            replicate_samples.append(sample)
        if not replicate_samples:
            continue
        task_rows.append(_task_proof_row(prompt, _average_replicates(replicate_samples)))

    payload = build_proof_payload(
        suite_source=suite_source,
        samples_per_task=samples_per_task,
        task_rows=task_rows,
        generated_at=generated_at,
    )
    return byte_attest.sign_for_org(org_id, payload, schema_version=PROOF_SCHEMA_VERSION, signed_at=generated_at)


def _average_replicates(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collapse a task's replicate samples into one measured-sample dict.

    Costs/latencies are averaged. The quality + dominance verdicts are taken from the
    WORST replicate (the most conservative): if any replicate's byte verdict is not
    ``held`` the task's byte state degrades, and if any replicate regressed the task's
    ``dominance`` is the worse verdict -- so replication can never launder a single
    bad outcome into a pass.
    """
    if len(samples) == 1:
        return samples[0]
    count = len(samples)
    averaged = dict(samples[0])
    for key in ("direct_cost", "byte_cost", "direct_latency", "byte_latency"):
        averaged[key] = sum(float(item.get(key) or 0.0) for item in samples) / count
    # Worst-of byte quality_state and dominance across replicates (conservative).
    accuracy = dict(samples[0].get("accuracy") if isinstance(samples[0].get("accuracy"), dict) else {})
    byte_states = [map_quality_state(str((item.get("accuracy") or {}).get("quality_state") or "")) for item in samples]
    accuracy["quality_state"] = _worst_quality_state(byte_states)
    direct_states = [map_quality_state(str((item.get("accuracy") or {}).get("direct_verifier_state") or "")) for item in samples]
    accuracy["direct_verifier_state"] = _worst_quality_state(direct_states)
    averaged["accuracy"] = accuracy
    averaged["dominance"] = _worst_dominance([str(item.get("dominance") or "neutral") for item in samples])
    return averaged


# Severity orderings (worst first) used to take the conservative replicate verdict.
_QUALITY_SEVERITY = (QUALITY_STATE_UNVERIFIED, QUALITY_STATE_REVIEW, QUALITY_STATE_HELD)
_DOMINANCE_SEVERITY = ("regressed", "neutral", "partial", "dominant")


def _worst_quality_state(states: Sequence[str]) -> str:
    """The most conservative quality state in ``states`` (unverified < review < held)."""
    for candidate in _QUALITY_SEVERITY:
        if candidate in states:
            return candidate
    return QUALITY_STATE_UNVERIFIED


def _worst_dominance(states: Sequence[str]) -> str:
    """The most conservative dominance verdict (regressed < neutral < partial < dominant)."""
    for candidate in _DOMINANCE_SEVERITY:
        if candidate in states:
            return candidate
    return "neutral"
