from __future__ import annotations

import hashlib
import math
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from . import byte_attest
from .byte_utils import QUALITY_GATE_PASS_STATES, normalize_quality_gate_state
from .exact_benchmark import run_exact_pair
from .exact_optimization import (
    METHOD_REGISTRY,
    MIN_GATE_SAMPLES,
    PairedMeasurement,
    evaluate_gate_window,
    percentile,
)
from .models import ByteAlias, ByteChatMessage, ByteChatSession
from .schemas import ChatRequest

PROOF_SCHEMA_VERSION = "byte.proof.v2"
MIN_PROOF_N = MIN_GATE_SAMPLES
MAX_SYNC_TASKS = 30
MAX_SAMPLES_PER_TASK = 3
MAX_SYNC_PAIRS = 60

QUALITY_STATE_HELD = "held"
QUALITY_STATE_REVIEW = "review"
QUALITY_STATE_UNVERIFIED = "unverified"

LaneRunner = Callable[..., Awaitable[dict[str, Any]]]

_T95: dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(str(prompt or "").encode("utf-8")).hexdigest()


def map_quality_state(verifier_state: str) -> str:
    state = normalize_quality_gate_state(verifier_state)
    if state in QUALITY_GATE_PASS_STATES:
        return QUALITY_STATE_HELD
    if state == QUALITY_STATE_REVIEW:
        return QUALITY_STATE_REVIEW
    return QUALITY_STATE_UNVERIFIED


def _reduction_pct(direct_value: float, byte_value: float) -> float:
    return 0.0 if direct_value <= 0 else round(((direct_value - byte_value) / direct_value) * 100.0, 4)


def _t95(df: int) -> float:
    if df <= 0:
        return float("inf")
    return _T95.get(df, 1.96)


def mean_ci95(values: Sequence[float]) -> tuple[float, float, float, float]:
    n = len(values)
    if n == 0:
        return 0.0, float("-inf"), float("inf"), float("inf")
    mean = sum(values) / n
    if n < 2:
        return round(mean, 4), float("-inf"), float("inf"), float("inf")
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    half_width = _t95(n - 1) * math.sqrt(variance / n)
    return (
        round(mean, 4),
        round(mean - half_width, 4),
        round(mean + half_width, 4),
        round(half_width, 4),
    )


def _task_proof_row(prompt: str, sample: dict[str, Any]) -> dict[str, Any]:
    accuracy = sample.get("accuracy") if isinstance(sample.get("accuracy"), dict) else {}
    direct_quality = map_quality_state(str(accuracy.get("direct_verifier_state") or ""))
    byte_quality = map_quality_state(str(accuracy.get("quality_state") or ""))
    return {
        "prompt_hash": prompt_hash(prompt),
        "pair_id": str(sample.get("pair_id") or ""),
        "certification_id": str(sample.get("certification_id") or ""),
        "method_id": str(sample.get("method_id") or "byte_exact_work"),
        "eligible": bool(sample.get("eligible", True)),
        "no_opportunity_reason": str(sample.get("no_opportunity_reason") or ""),
        "measurement_basis": str(sample.get("measurement_basis") or "paired_certified"),
        "endpoint_identity_match": bool(sample.get("endpoint_identity_match", True)),
        "usage_trusted": bool(sample.get("usage_trusted", True)),
        "direct": {
            "cost_usd": round(float(sample.get("direct_cost") or 0.0), 10),
            "ttft_ms": round(float(sample.get("direct_ttft_ms") or sample.get("direct_latency") or 0.0), 3),
            "latency_ms": round(float(sample.get("direct_latency") or 0.0), 3),
            "quality_state": direct_quality,
        },
        "byte": {
            "cost_usd": round(float(sample.get("byte_cost") or 0.0), 10),
            "ttft_ms": round(float(sample.get("byte_ttft_ms") or sample.get("byte_latency") or 0.0), 3),
            "latency_ms": round(float(sample.get("byte_latency") or 0.0), 3),
            "quality_state": byte_quality,
        },
        "quality_validator": accuracy.get("validator") if isinstance(accuracy.get("validator"), dict) else {},
        "dominance_status": str(sample.get("dominance") or "neutral"),
    }


def _measurement(row: dict[str, Any]) -> PairedMeasurement:
    return PairedMeasurement(
        direct_cost_usd=float(row["direct"]["cost_usd"]),
        byte_cost_usd=float(row["byte"]["cost_usd"]),
        direct_ttft_ms=float(row["direct"]["ttft_ms"]),
        byte_ttft_ms=float(row["byte"]["ttft_ms"]),
        direct_latency_ms=float(row["direct"]["latency_ms"]),
        byte_latency_ms=float(row["byte"]["latency_ms"]),
        direct_quality_passed=row["direct"]["quality_state"] == QUALITY_STATE_HELD,
        byte_quality_passed=row["byte"]["quality_state"] == QUALITY_STATE_HELD,
        endpoint_identity_match=bool(row.get("endpoint_identity_match")),
        usage_trusted=bool(row.get("usage_trusted")),
        eligible=bool(row.get("eligible")),
        created_at=datetime.now(UTC),
    )


def aggregate_proof(tasks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    measurements = [_measurement(row) for row in tasks]
    eligible = [measurement for measurement in measurements if measurement.eligible]
    direct_cost = sum(item.direct_cost_usd for item in eligible)
    byte_cost = sum(item.byte_cost_usd for item in eligible)
    evaluation = evaluate_gate_window(measurements)
    latency_deltas = [item.byte_latency_ms - item.direct_latency_ms for item in eligible]
    ttft_deltas = [item.byte_ttft_ms - item.direct_ttft_ms for item in eligible]
    aggregate = {
        "paired_samples": len(tasks),
        "eligible_samples": len(eligible),
        "eligibility_rate_pct": round((len(eligible) / len(tasks) * 100.0) if tasks else 0.0, 4),
        "direct_cost_usd": round(direct_cost, 10),
        "byte_cost_usd": round(byte_cost, 10),
        "weighted_cost_reduction_pct": round(((direct_cost - byte_cost) / direct_cost * 100.0) if direct_cost > 0 else 0.0, 4),
        "direct_pass_byte_fail_count": evaluation.direct_pass_byte_fail_count,
        "endpoint_identity_violations": sum(1 for row in tasks if not row.get("endpoint_identity_match")),
        "usage_untrusted_count": sum(1 for row in tasks if not row.get("usage_trusted")),
        "ttft_delta_p50_ms": round(percentile(ttft_deltas, 0.50), 3),
        "latency_delta_p50_ms": round(percentile(latency_deltas, 0.50), 3),
        "latency_delta_p95_ms": round(percentile(latency_deltas, 0.95), 3),
    }
    return {
        "aggregate": aggregate,
        "confidence": {
            "cost_reduction_lcb_pct": evaluation.cost_reduction_lcb_pct,
            "ttft_delta_ucb_ms": evaluation.ttft_delta_ucb_ms,
            "p50_delta_ucb_ms": evaluation.p50_delta_ucb_ms,
            "p95_delta_ucb_ms": evaluation.p95_delta_ucb_ms,
        },
        "passed": evaluation.passed,
        "refusal_reason": "" if evaluation.passed else evaluation.reason,
    }


def proof_verdict(
    *,
    n: int,
    aggregate: dict[str, Any],
    ci_half_widths: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    _ = ci_half_widths
    if n < MIN_PROOF_N:
        return False, f"BYTE_PROOF_N_BELOW_FLOOR: n={n} < min {MIN_PROOF_N}"
    if int(aggregate.get("direct_pass_byte_fail_count") or 0):
        return False, "BYTE_PROOF_QUALITY_REGRESSION"
    if float(aggregate.get("weighted_cost_reduction_pct") or 0.0) < 25.0:
        return False, "BYTE_PROOF_COST_REDUCTION_BELOW_SLO"
    return True, ""


def build_proof_payload(
    *,
    suite_source: str,
    samples_per_task: int,
    task_rows: Sequence[dict[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    result = aggregate_proof(task_rows)
    reasons: dict[str, int] = {}
    for row in task_rows:
        reason = str(row.get("no_opportunity_reason") or "")
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "schema_version": PROOF_SCHEMA_VERSION,
        "generated_at": str(generated_at),
        "suite_source": str(suite_source),
        "n": len(task_rows),
        "eligible_n": int(result["aggregate"]["eligible_samples"]),
        "samples_per_task": int(samples_per_task),
        "tasks": list(task_rows),
        "aggregate": result["aggregate"],
        "confidence": result["confidence"],
        "passed": bool(result["passed"]),
        "refusal_reason": str(result["refusal_reason"]),
        "no_opportunity_reasons": [
            {"reason": reason, "count": count}
            for reason, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


async def recent_user_prompts(session: AsyncSession, org_id: int, *, limit: int) -> list[str]:
    rows = await session.execute(
        select(ByteChatMessage.content, ByteChatMessage.created_at, ByteChatMessage.id)
        .join(ByteChatSession, ByteChatSession.id == ByteChatMessage.session_id)
        .where(ByteChatSession.org_id == org_id, ByteChatMessage.role == "user")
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


def _resolve_suite(
    *,
    suite: Sequence[str] | None,
    history_prompts: Sequence[str] | None,
) -> tuple[list[str], str]:
    explicit = [str(item).strip() for item in (suite or []) if str(item).strip()]
    if explicit:
        return explicit, "suite"
    sampled = [str(item).strip() for item in (history_prompts or []) if str(item).strip()]
    if sampled:
        return sampled, "history"
    raise ValueError("BYTE_PROOF_NO_TASKS")


async def _resolve_model(session: AsyncSession, org_id: int, requested: str | None) -> str:
    query = select(ByteAlias).where(ByteAlias.org_id == int(org_id), ByteAlias.enabled.is_(True)).order_by(ByteAlias.id.asc())
    if requested:
        row = (await session.execute(query.where(ByteAlias.alias == requested).limit(1))).scalar_one_or_none()
        if row is None:
            raise LookupError("BYTE_MODEL_NOT_FOUND")
        return row.alias
    rows = list((await session.execute(query.limit(2))).scalars())
    if not rows:
        raise LookupError("BYTE_ALIAS_NOT_CONFIGURED")
    if len(rows) != 1:
        raise ValueError("BYTE_PROOF_MODEL_REQUIRED")
    return rows[0].alias


async def run_proof(
    session: AsyncSession,
    org_id: int,
    *,
    suite: Sequence[str] | None = None,
    from_history_n: int | None = None,
    samples_per_task: int = 1,
    generated_at: str,
    model_alias: str | None = None,
    harness: str = "admin",
    method_ids: Sequence[str] | None = None,
    stream: bool = False,
    lane_runner: LaneRunner | None = None,
) -> dict[str, Any]:
    history = await recent_user_prompts(session, org_id, limit=int(from_history_n)) if from_history_n is not None and not suite else []
    prompts, suite_source = _resolve_suite(suite=suite, history_prompts=history)
    repetitions = max(1, min(int(samples_per_task or 1), MAX_SAMPLES_PER_TASK))
    selected_methods = list(method_ids or ["byte_exact_work"])
    unknown = [method_id for method_id in selected_methods if method_id not in METHOD_REGISTRY]
    if unknown:
        raise ValueError(f"BYTE_OPTIMIZATION_METHOD_NOT_FOUND: {unknown[0]}")
    pair_count = len(prompts) * repetitions * len(selected_methods)
    if pair_count > MAX_SYNC_PAIRS:
        raise ValueError(f"BYTE_PROOF_TOO_MANY_PAIRS: {pair_count} > {MAX_SYNC_PAIRS}")
    resolved_model = ""
    if lane_runner is None:
        resolved_model = await _resolve_model(session, org_id, model_alias)

    task_rows: list[dict[str, Any]] = []
    for prompt in prompts:
        for method_id in selected_methods:
            for _index in range(repetitions):
                if lane_runner is not None:
                    sample = await lane_runner(session, org_id, prompt=prompt)
                    sample = {"method_id": method_id, **dict(sample or {})}
                else:
                    request = ChatRequest(
                        model=resolved_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0,
                        stream=stream,
                        metadata={
                            "_byte_client": {
                                "harness": harness,
                                "integration": harness,
                                "model_alias": resolved_model,
                            }
                        },
                    )
                    sample = await run_exact_pair(
                        session,
                        org_id,
                        request=request,
                        method_id=method_id,
                        harness=harness,
                        api_surface="chat",
                    )
                task_rows.append(_task_proof_row(prompt, sample))

    payload = build_proof_payload(
        suite_source=suite_source,
        samples_per_task=repetitions,
        task_rows=task_rows,
        generated_at=generated_at,
    )
    payload["model_alias"] = resolved_model or "injected"
    payload["harness"] = harness
    payload["method_ids"] = selected_methods
    return byte_attest.sign_for_org(
        org_id,
        payload,
        schema_version=PROOF_SCHEMA_VERSION,
        signed_at=generated_at,
    )


def _average_replicates(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}
    if len(samples) == 1:
        return dict(samples[0])
    count = len(samples)
    averaged = dict(samples[0])
    for key in ("direct_cost", "byte_cost", "direct_latency", "byte_latency", "direct_ttft_ms", "byte_ttft_ms"):
        averaged[key] = sum(float(item.get(key) or 0.0) for item in samples) / count
    accuracy = dict(averaged.get("accuracy") or {})
    byte_states = [map_quality_state(str((item.get("accuracy") or {}).get("quality_state") or "")) for item in samples]
    direct_states = [map_quality_state(str((item.get("accuracy") or {}).get("direct_verifier_state") or "")) for item in samples]
    accuracy["quality_state"] = _worst_quality_state(byte_states)
    accuracy["direct_verifier_state"] = _worst_quality_state(direct_states)
    averaged["accuracy"] = accuracy
    averaged["dominance"] = _worst_dominance([str(item.get("dominance") or "neutral") for item in samples])
    averaged["eligible"] = all(bool(item.get("eligible", True)) for item in samples)
    return averaged


def _worst_quality_state(states: Sequence[str]) -> str:
    for candidate in (QUALITY_STATE_UNVERIFIED, QUALITY_STATE_REVIEW, QUALITY_STATE_HELD):
        if candidate in states:
            return candidate
    return QUALITY_STATE_UNVERIFIED


def _worst_dominance(states: Sequence[str]) -> str:
    for candidate in ("regressed", "neutral", "partial", "dominant"):
        if candidate in states:
            return candidate
    return "neutral"
