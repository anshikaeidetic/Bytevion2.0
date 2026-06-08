from __future__ import annotations

import asyncio
import math
from typing import Any
from uuid import uuid4

from byte_api import byte_attest, byte_prove
from byte_api.byte_utils import byte_dominance_status
from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteChatMessage, ByteChatSession, ByteUser, Organization

_GENERATED_AT = "2026-06-08T00:00:00+00:00"


# --------------------------------------------------------------------------------------
# Deterministic sample builders (NO provider calls). A sample mirrors the
# dominance_benchmark._measured_sample shape the proof aggregates over.
# --------------------------------------------------------------------------------------

def _sample(
    *,
    direct_cost: float,
    byte_cost: float,
    direct_latency: int,
    byte_latency: int,
    byte_state: str = "quality_held",
    direct_state: str = "quality_held",
    tokens_saved: int = 0,
) -> dict[str, Any]:
    # The per-task dominance verdict is the REAL never-worse oracle over the pair, exactly
    # as _measured_sample computes it -- so the test's never_worse/dominance figures come
    # from byte_dominance_status, not a hand-set label.
    dominance = byte_dominance_status(byte_cost - direct_cost, byte_latency - direct_latency, byte_state, tokens_saved)
    return {
        "error": False,
        "direct_cost": direct_cost,
        "byte_cost": byte_cost,
        "direct_latency": direct_latency,
        "byte_latency": byte_latency,
        "tokens_saved": tokens_saved,
        "dominance": dominance,
        "accuracy": {"quality_state": byte_state, "direct_verifier_state": direct_state},
        "direct_request_id": 1,
        "byte_request_id": 2,
    }


def _dominant_task() -> dict[str, Any]:
    # Byte cheaper AND faster, verifier held -> dominant, never-worse, held.
    return _sample(direct_cost=0.10, byte_cost=0.06, direct_latency=1000, byte_latency=700)


# --------------------------------------------------------------------------------------
# Pure CI + reduction math.
# --------------------------------------------------------------------------------------

def test_reduction_pct_matches_definition() -> None:
    assert byte_prove._reduction_pct(0.10, 0.06) == 40.0
    assert byte_prove._reduction_pct(1000.0, 700.0) == 30.0
    # Non-positive baseline can never fabricate a reduction.
    assert byte_prove._reduction_pct(0.0, 0.0) == 0.0


def test_mean_ci95_constant_values_is_zero_width() -> None:
    # Identical observations have zero sample variance -> a zero-width CI at the mean.
    mean, lo, hi, half_width = byte_prove.mean_ci95([40.0, 40.0, 40.0, 40.0, 40.0])
    assert mean == 40.0
    assert half_width == 0.0
    assert lo == hi == 40.0


def test_mean_ci95_known_student_t() -> None:
    # n=5, mean 30, sample sd = 5*sqrt(2) ~ 7.0711, se = sd/sqrt(5), t.95(df=4)=2.776.
    values = [20.0, 25.0, 30.0, 35.0, 40.0]
    mean, lo, hi, half_width = byte_prove.mean_ci95(values)
    assert mean == 30.0
    sd = math.sqrt(sum((v - 30.0) ** 2 for v in values) / 4)
    expected_hw = 2.776 * (sd / math.sqrt(5))
    assert abs(half_width - expected_hw) < 1e-3
    assert abs(lo - (30.0 - expected_hw)) < 1e-3
    assert abs(hi - (30.0 + expected_hw)) < 1e-3


def test_mean_ci95_single_sample_is_undefined() -> None:
    # n<2 has no estimable spread: an infinite half-width, not a false-precision point.
    mean, lo, hi, half_width = byte_prove.mean_ci95([42.0])
    assert mean == 42.0
    assert math.isinf(half_width)
    assert math.isinf(hi) and math.isinf(-lo)


def test_map_quality_state_collapses_to_proof_vocabulary() -> None:
    assert byte_prove.map_quality_state("quality_held") == "held"
    assert byte_prove.map_quality_state("quality_improved") == "held"
    assert byte_prove.map_quality_state("passed_verification") == "held"
    assert byte_prove.map_quality_state("passed_basic") == "held"  # normalizes to held
    assert byte_prove.map_quality_state("review") == "review"
    assert byte_prove.map_quality_state("needs_review") == "review"
    assert byte_prove.map_quality_state("failed_guard") == "unverified"
    assert byte_prove.map_quality_state("failed_verification") == "unverified"
    assert byte_prove.map_quality_state("not_measured") == "unverified"
    assert byte_prove.map_quality_state("") == "unverified"


# --------------------------------------------------------------------------------------
# Aggregate + never_worse_count via the real oracle.
# --------------------------------------------------------------------------------------

def test_aggregate_never_worse_and_quality_counts() -> None:
    tasks = [byte_prove._task_proof_row(f"p{i}", _dominant_task()) for i in range(5)]
    # Add one regressed task: byte more expensive AND slower, so the oracle says regressed.
    regressed = _sample(direct_cost=0.05, byte_cost=0.09, direct_latency=500, byte_latency=900)
    assert regressed["dominance"] == "regressed"
    tasks.append(byte_prove._task_proof_row("p_reg", regressed))

    agg = byte_prove.aggregate_proof(tasks)
    assert agg["aggregate"]["never_worse_count"] == 5  # the 5 dominant; the regressed is excluded
    assert agg["aggregate"]["dominance_pass_rate"] == round(5 / 6, 4)
    assert agg["aggregate"]["quality_held_count"] == 6  # all six byte lanes were held
    assert agg["ci"]["cost_reduction_pct_ci95"][0] <= agg["aggregate"]["cost_reduction_pct"] <= agg["ci"]["cost_reduction_pct_ci95"][1]


def test_unverified_byte_state_not_counted_as_held() -> None:
    held = byte_prove._task_proof_row("ok", _dominant_task())
    unverified = byte_prove._task_proof_row(
        "bad",
        _sample(direct_cost=0.10, byte_cost=0.06, direct_latency=1000, byte_latency=700, byte_state="failed_verification"),
    )
    agg = byte_prove.aggregate_proof([held, unverified])
    assert agg["aggregate"]["quality_held_count"] == 1
    assert unverified["byte"]["quality_state"] == "unverified"


# --------------------------------------------------------------------------------------
# Honest verdict: refuse weak-n, wide CI, and regression; pass only when powered + never-worse.
# --------------------------------------------------------------------------------------

def test_passed_false_below_n_floor_with_refusal_reason() -> None:
    tasks = [byte_prove._task_proof_row(f"p{i}", _dominant_task()) for i in range(byte_prove.MIN_PROOF_N - 1)]
    payload = byte_prove.build_proof_payload(
        suite_source="suite", samples_per_task=1, task_rows=tasks, generated_at=_GENERATED_AT
    )
    assert payload["passed"] is False
    assert payload["refusal_reason"].startswith("BYTE_PROOF_N_BELOW_FLOOR")
    assert payload["n"] == byte_prove.MIN_PROOF_N - 1


def test_passed_false_on_regression_even_with_tight_ci() -> None:
    # Isolate the regression branch: feed proof_verdict a tight (zero-width) CI and an
    # aggregate where one of n tasks is not never-worse. The verdict must refuse with the
    # REGRESSION reason (not the CI-width reason), proving never-worse is enforced.
    n = byte_prove.MIN_PROOF_N
    aggregate = {"never_worse_count": n - 1, "dominance_pass_rate": 0.5, "quality_held_count": n}
    passed, reason = byte_prove.proof_verdict(n=n, aggregate=aggregate, ci_half_widths={"cost": 0.0, "latency": 0.0})
    assert passed is False
    assert reason.startswith("BYTE_PROOF_REGRESSION")
    assert "1 of" in reason


def test_passed_false_on_regression_full_payload_refuses() -> None:
    # End to end: a payload containing a regressed task is never passed=true (whether the
    # CI-width or the regression guard trips first, the honest answer is a refusal).
    tasks = [byte_prove._task_proof_row(f"p{i}", _dominant_task()) for i in range(byte_prove.MIN_PROOF_N)]
    tasks.append(byte_prove._task_proof_row("reg", _sample(direct_cost=0.05, byte_cost=0.09, direct_latency=500, byte_latency=900)))
    payload = byte_prove.build_proof_payload(
        suite_source="suite", samples_per_task=1, task_rows=tasks, generated_at=_GENERATED_AT
    )
    assert payload["passed"] is False
    assert payload["refusal_reason"] != ""


def test_passed_false_on_wide_ci() -> None:
    # Wildly dispersed per-task reductions blow the CI half-width past the cap even though
    # n is above the floor and no task regressed.
    samples = [
        _sample(direct_cost=0.10, byte_cost=0.099, direct_latency=1000, byte_latency=999),  # ~1% reduction
        _sample(direct_cost=0.10, byte_cost=0.01, direct_latency=1000, byte_latency=100),  # ~90% reduction
        _sample(direct_cost=0.10, byte_cost=0.05, direct_latency=1000, byte_latency=500),
        _sample(direct_cost=0.10, byte_cost=0.02, direct_latency=1000, byte_latency=900),
        _sample(direct_cost=0.10, byte_cost=0.08, direct_latency=1000, byte_latency=200),
    ]
    tasks = [byte_prove._task_proof_row(f"p{i}", s) for i, s in enumerate(samples)]
    payload = byte_prove.build_proof_payload(
        suite_source="suite", samples_per_task=1, task_rows=tasks, generated_at=_GENERATED_AT
    )
    assert payload["passed"] is False
    assert payload["refusal_reason"].startswith("BYTE_PROOF_CI_TOO_WIDE")


def test_passed_true_when_powered_tight_and_never_worse() -> None:
    tasks = [byte_prove._task_proof_row(f"p{i}", _dominant_task()) for i in range(byte_prove.MIN_PROOF_N)]
    payload = byte_prove.build_proof_payload(
        suite_source="suite", samples_per_task=1, task_rows=tasks, generated_at=_GENERATED_AT
    )
    assert payload["passed"] is True
    assert payload["refusal_reason"] == ""
    assert payload["aggregate"]["never_worse_count"] == byte_prove.MIN_PROOF_N
    assert payload["aggregate"]["cost_reduction_pct"] == 40.0
    assert payload["aggregate"]["latency_reduction_pct"] == 30.0


def test_empty_suite_signs_an_honest_zero_n_refusal() -> None:
    payload = byte_prove.build_proof_payload(
        suite_source="history", samples_per_task=1, task_rows=[], generated_at=_GENERATED_AT
    )
    assert payload["n"] == 0
    assert payload["passed"] is False
    assert payload["refusal_reason"].startswith("BYTE_PROOF_N_BELOW_FLOOR")
    assert payload["tasks"] == []


# --------------------------------------------------------------------------------------
# Payload shape contract (the CLI verifier renders exactly these keys).
# --------------------------------------------------------------------------------------

def test_payload_shape_matches_contract() -> None:
    tasks = [byte_prove._task_proof_row(f"p{i}", _dominant_task()) for i in range(byte_prove.MIN_PROOF_N)]
    payload = byte_prove.build_proof_payload(
        suite_source="suite", samples_per_task=2, task_rows=tasks, generated_at=_GENERATED_AT
    )
    assert set(payload) == {
        "schema_version", "generated_at", "suite_source", "n", "samples_per_task",
        "tasks", "aggregate", "ci", "passed", "refusal_reason",
    }
    assert payload["schema_version"] == byte_prove.PROOF_SCHEMA_VERSION
    assert payload["suite_source"] == "suite"
    assert payload["samples_per_task"] == 2
    for task in payload["tasks"]:
        assert set(task) == {"prompt_hash", "direct", "byte", "dominance_status"}
        for lane in ("direct", "byte"):
            assert set(task[lane]) == {"cost_usd", "latency_ms", "quality_state"}
            assert task[lane]["quality_state"] in {"held", "review", "unverified"}
    assert set(payload["aggregate"]) == {
        "cost_reduction_pct", "latency_reduction_pct", "never_worse_count", "dominance_pass_rate", "quality_held_count",
    }
    assert set(payload["ci"]) == {"cost_reduction_pct_ci95", "latency_reduction_pct_ci95"}
    assert len(payload["ci"]["cost_reduction_pct_ci95"]) == 2


# --------------------------------------------------------------------------------------
# Signed envelope verifies via byte_attest.verify_for_org (integrity), end to end via
# run_proof with an INJECTED deterministic lane runner (no real provider calls).
# --------------------------------------------------------------------------------------

async def _run_signed_proof_via_injected_runner() -> None:
    await init_db()
    async with SessionLocal() as session:
        org = Organization(name=f"Prove {uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        org_id = org.id

        calls: list[str] = []

        async def fake_runner(_session: Any, _org_id: int, *, prompt: str, **_kwargs: Any) -> dict[str, Any]:
            calls.append(prompt)
            return _dominant_task()

        suite = [f"prove task {i}" for i in range(byte_prove.MIN_PROOF_N)]
        envelope = await byte_prove.run_proof(
            session, org_id, suite=suite, samples_per_task=1, generated_at=_GENERATED_AT, lane_runner=fake_runner,
        )

        # The runner ran once per task and no real provider was touched.
        assert calls == suite

        # Envelope shape + offline verification under the right org; a wrong org fails.
        assert envelope["schema_version"] == byte_prove.PROOF_SCHEMA_VERSION
        ok, reason = byte_attest.verify_for_org(org_id, envelope)
        assert ok is True, reason
        ok_wrong, _ = byte_attest.verify_for_org(org_id + 99991, envelope)
        assert ok_wrong is False

        # A tampered payload no longer verifies (the proof is integrity-bound).
        tampered = {**envelope, "payload": {**envelope["payload"], "passed": True, "n": 9999}}
        ok_t, reason_t = byte_attest.verify_for_org(org_id, tampered)
        assert ok_t is False
        assert reason_t == "BYTE_ATTEST_PAYLOAD_TAMPERED"

        payload = envelope["payload"]
        assert payload["n"] == byte_prove.MIN_PROOF_N
        assert payload["suite_source"] == "suite"
        assert payload["passed"] is True
        assert payload["aggregate"]["never_worse_count"] == byte_prove.MIN_PROOF_N


def test_run_proof_signs_and_verifies_via_attest() -> None:
    asyncio.run(_run_signed_proof_via_injected_runner())


async def _run_from_history_samples_recent_user_prompts() -> None:
    await init_db()
    async with SessionLocal() as session:
        org = Organization(name=f"Prove-Hist {uuid4().hex[:8]}")
        session.add(org)
        await session.flush()
        user = ByteUser(id=uuid4().hex, org_id=org.id, email=f"hist-{uuid4().hex[:8]}@byte.local", password_hash="x", role="owner")
        session.add(user)
        await session.flush()
        chat = ByteChatSession(id=uuid4().hex, org_id=org.id, user_id=user.id, title="t")
        session.add(chat)
        await session.flush()
        # Seed user + assistant messages; only user prompts, newest first, must be sampled.
        from datetime import UTC, datetime

        base = datetime(2026, 6, 8, 12, 0, 0, tzinfo=UTC)
        for index in range(byte_prove.MIN_PROOF_N + 2):
            session.add(ByteChatMessage(id=uuid4().hex, session_id=chat.id, role="user", content=f"hist prompt {index}", created_at=base.replace(minute=index)))
            session.add(ByteChatMessage(id=uuid4().hex, session_id=chat.id, role="assistant", content=f"answer {index}", created_at=base.replace(minute=index, second=30)))
        await session.flush()

        prompts = await byte_prove.recent_user_prompts(session, org.id, limit=byte_prove.MIN_PROOF_N)
        assert len(prompts) == byte_prove.MIN_PROOF_N
        # Newest first: the highest-index prompts come back, and no assistant content leaks in.
        assert prompts[0] == f"hist prompt {byte_prove.MIN_PROOF_N + 1}"
        assert all(p.startswith("hist prompt") for p in prompts)

        async def fake_runner(_session: Any, _org_id: int, *, prompt: str, **_kwargs: Any) -> dict[str, Any]:
            return _dominant_task()

        envelope = await byte_prove.run_proof(
            session, org.id, from_history_n=byte_prove.MIN_PROOF_N, samples_per_task=1, generated_at=_GENERATED_AT, lane_runner=fake_runner,
        )
        assert envelope["payload"]["suite_source"] == "history"
        assert envelope["payload"]["n"] == byte_prove.MIN_PROOF_N
        ok, reason = byte_attest.verify_for_org(org.id, envelope)
        assert ok is True, reason


def test_run_proof_from_history_samples_user_prompts() -> None:
    asyncio.run(_run_from_history_samples_recent_user_prompts())


async def _run_replicates_take_worst_verdict() -> None:
    # Replication must never launder a bad outcome: a held replicate + an unverified
    # replicate of the same task degrades the task's byte state to unverified, and a
    # dominant + regressed pair degrades dominance to regressed.
    good = _dominant_task()
    bad = _sample(direct_cost=0.10, byte_cost=0.06, direct_latency=1000, byte_latency=700, byte_state="failed_verification")
    averaged = byte_prove._average_replicates([good, bad])
    row = byte_prove._task_proof_row("t", averaged)
    assert row["byte"]["quality_state"] == "unverified"

    dom = _dominant_task()
    reg = _sample(direct_cost=0.05, byte_cost=0.09, direct_latency=500, byte_latency=900)
    averaged2 = byte_prove._average_replicates([dom, reg])
    row2 = byte_prove._task_proof_row("t2", averaged2)
    assert row2["dominance_status"] == "regressed"


def test_replicates_take_worst_verdict() -> None:
    asyncio.run(_run_replicates_take_worst_verdict())
