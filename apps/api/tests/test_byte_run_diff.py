"""Tests for the counterfactual RUN-DIFF (F-proof run-diff).

The diff + CI math is PURE, so most tests drive it directly with hand-built recorded /
replayed turn shapes (no provider, no DB). The end-to-end ``run_diff`` is exercised against
a real (sqlite) bundle with an INJECTED deterministic turn runner, so the pinned-tool replay,
the N-sample CIs, the tool-sequence divergence, and the signed envelope are all checked
without a real provider call. The honesty contract (never byte-exact, pinned-tool note,
dominance status) is asserted on the emitted payload.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from byte_api import byte_attest, byte_recorder, byte_run_diff
from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import Organization
from sqlalchemy import select  # noqa: F401  (kept for parity with sibling tests / future use)

_GENERATED_AT = "2026-06-09T00:00:00+00:00"


def _turn(content: str, *, tool_names: list[str], cost: float, latency: int) -> dict[str, Any]:
    return {
        "content": content,
        "tool_calls": [{"function": {"name": name}} for name in tool_names],
        "cost_usd": cost,
        "latency_ms": latency,
    }


# --------------------------------------------------------------------------------------
# Pure tool-sequence divergence + output similarity.
# --------------------------------------------------------------------------------------

def test_tool_sequence_divergence_zero_on_identical_order() -> None:
    a = [{"function": {"name": "search"}}, {"function": {"name": "read"}}]
    b = [{"function": {"name": "search"}}, {"function": {"name": "read"}}]
    assert byte_run_diff.tool_sequence_divergence(a, b) == 0


def test_tool_sequence_divergence_counts_reorder_substitution_and_length_gap() -> None:
    base = [{"function": {"name": "search"}}, {"function": {"name": "read"}}]
    # A reorder is 2 positional mismatches.
    reordered = [{"function": {"name": "read"}}, {"function": {"name": "search"}}]
    assert byte_run_diff.tool_sequence_divergence(base, reordered) == 2
    # One substitution.
    substituted = [{"function": {"name": "search"}}, {"function": {"name": "write"}}]
    assert byte_run_diff.tool_sequence_divergence(base, substituted) == 1
    # An extra trailing call (length gap of 1, same prefix).
    longer = [{"function": {"name": "search"}}, {"function": {"name": "read"}}, {"function": {"name": "write"}}]
    assert byte_run_diff.tool_sequence_divergence(base, longer) == 1
    # A dropped call.
    shorter = [{"function": {"name": "search"}}]
    assert byte_run_diff.tool_sequence_divergence(base, shorter) == 1


def test_output_similarity_is_high_for_same_text_and_low_for_unrelated() -> None:
    same = byte_run_diff.output_similarity("Configure the gateway routing policy.", "Configure the gateway routing policy.")
    assert same >= 0.85
    unrelated = byte_run_diff.output_similarity("Configure the gateway routing policy.", "banana")
    assert 0.0 <= unrelated <= same
    # Two empty answers are trivially identical (1.0), never a divide-by-zero.
    assert byte_run_diff.output_similarity("", "") == 1.0


def test_safe_delta_pct_handles_zero_baseline() -> None:
    assert byte_run_diff._safe_delta_pct(0.10, 0.06) == -40.0  # candidate 40% cheaper
    assert byte_run_diff._safe_delta_pct(0.10, 0.15) == 50.0   # candidate 50% pricier
    assert byte_run_diff._safe_delta_pct(0.0, 0.05) == 0.0     # free baseline -> no claim


# --------------------------------------------------------------------------------------
# Per-sample diff + N-sample aggregate CI math.
# --------------------------------------------------------------------------------------

def test_diff_one_sample_sums_cost_and_critical_path_latency() -> None:
    recorded = [_turn("a", tool_names=["search"], cost=0.10, latency=1000), _turn("final", tool_names=[], cost=0.05, latency=500)]
    replayed = [_turn("a", tool_names=["search"], cost=0.06, latency=700), _turn("final", tool_names=[], cost=0.03, latency=300)]
    diff = byte_run_diff.diff_one_sample(recorded_turns=recorded, replayed_turns=replayed)
    assert diff["from_cost_usd"] == 0.15
    assert diff["to_cost_usd"] == 0.09
    assert diff["from_latency_ms"] == 1500
    assert diff["to_latency_ms"] == 1000
    assert diff["cost_delta_pct"] == byte_run_diff._safe_delta_pct(0.15, 0.09)
    # Identical tool sequence -> zero divergence.
    assert diff["tool_sequence_divergence"] == 0


def test_diff_one_sample_flags_tool_sequence_divergence() -> None:
    recorded = [_turn("a", tool_names=["search", "read"], cost=0.1, latency=100)]
    replayed = [_turn("a", tool_names=["read", "search"], cost=0.1, latency=100)]
    diff = byte_run_diff.diff_one_sample(recorded_turns=recorded, replayed_turns=replayed)
    assert diff["tool_sequence_divergence"] == 2


def test_aggregate_run_diff_emits_documented_contract_with_ci() -> None:
    # Three replicate samples, each a candidate ~40% cheaper / ~30% faster with identical tools
    # and matching output -> a dominant verdict with a tight cost-delta CI.
    samples = [
        {"from_cost_usd": 0.10, "to_cost_usd": 0.06, "from_latency_ms": 1000, "to_latency_ms": 700, "cost_delta_pct": -40.0, "latency_delta_pct": -30.0, "tool_sequence_divergence": 0, "output_similarity": 0.97},
        {"from_cost_usd": 0.10, "to_cost_usd": 0.062, "from_latency_ms": 1000, "to_latency_ms": 720, "cost_delta_pct": -38.0, "latency_delta_pct": -28.0, "tool_sequence_divergence": 0, "output_similarity": 0.95},
        {"from_cost_usd": 0.10, "to_cost_usd": 0.058, "from_latency_ms": 1000, "to_latency_ms": 690, "cost_delta_pct": -42.0, "latency_delta_pct": -31.0, "tool_sequence_divergence": 0, "output_similarity": 0.96},
    ]
    out = byte_run_diff.aggregate_run_diff(bundle_id="b-1", from_model="gpt-strong", to_model="gpt-cheap", samples=samples)
    assert set(out) == {"bundle_id", "from", "to", "cost_delta_pct", "latency_delta_pct", "tool_sequence_divergence", "output_similarity", "samples", "ci", "dominance_status", "note"}
    assert out["bundle_id"] == "b-1"
    assert out["from"] == {"model": "gpt-strong", "total_cost_usd": 0.1, "total_latency_ms": 1000}
    assert out["to"]["model"] == "gpt-cheap"
    assert out["samples"] == 3
    # Mean cost delta ~ -40%, with a finite 95% CI bracketing it (never byte-exact).
    assert -42.0 <= out["cost_delta_pct"] <= -38.0
    lo, hi = out["ci"]["cost_delta_pct_ci95"]
    assert lo <= out["cost_delta_pct"] <= hi
    assert lo > float("-inf") and hi < float("inf")
    # Identical tools across all samples -> zero divergence; cheaper + faster + held -> dominant.
    assert out["tool_sequence_divergence"] == 0
    assert out["dominance_status"] == "dominant"
    assert out["note"] == byte_run_diff.RUN_DIFF_NOTE
    assert "never byte-exact" in out["note"]


def test_aggregate_run_diff_low_similarity_is_not_dominant() -> None:
    # A candidate that is cheaper but whose output diverged hard cannot be branded dominant:
    # the quality state is not certified, so the never-worse oracle returns at most partial.
    samples = [
        {"from_cost_usd": 0.10, "to_cost_usd": 0.05, "from_latency_ms": 1000, "to_latency_ms": 600, "cost_delta_pct": -50.0, "latency_delta_pct": -40.0, "tool_sequence_divergence": 3, "output_similarity": 0.2},
        {"from_cost_usd": 0.10, "to_cost_usd": 0.05, "from_latency_ms": 1000, "to_latency_ms": 600, "cost_delta_pct": -50.0, "latency_delta_pct": -40.0, "tool_sequence_divergence": 4, "output_similarity": 0.25},
    ]
    out = byte_run_diff.aggregate_run_diff(bundle_id="b-2", from_model="a", to_model="b", samples=samples)
    assert out["dominance_status"] != "dominant"
    # The worst observed divergence is surfaced (max over samples), an honest quality signal.
    assert out["tool_sequence_divergence"] == 4


# --------------------------------------------------------------------------------------
# Pinned tool_exec: replays the recorded results in order, never a live tool.
# --------------------------------------------------------------------------------------

def test_pinned_tool_exec_replays_recorded_results_in_order() -> None:
    async def _run() -> None:
        recorded = [
            {"name": "search", "arguments": {"q": "a"}, "result": "result-A"},
            {"name": "read", "arguments": {"path": "b"}, "result": "result-B"},
        ]
        pinned = byte_run_diff.pinned_tool_exec_for_turn(recorded)
        # Positional consumption: same order the recording observed.
        assert await pinned("search", {"q": "a"}) == "result-A"
        assert await pinned("read", {"path": "b"}) == "result-B"
        # An out-of-budget / extra call the recording never saw returns an explicit pinned-miss
        # marker, NOT a live tool execution -- the environment stays fixed during a diff.
        miss = await pinned("delete", {})
        assert "no recorded tool result" in miss

    asyncio.run(_run())


# --------------------------------------------------------------------------------------
# End-to-end run_diff over a real seeded bundle with an injected (deterministic) runner.
# --------------------------------------------------------------------------------------

async def _seed_bundle(session: Any, org_id: int) -> str:
    """Record + persist a 2-turn agentic bundle (turn 1 calls a tool, turn 2 answers)."""
    rec = byte_recorder.RunRecorder(org_id=org_id, session_id="sess-x", label="agentic")
    rec.begin_turn({"model": "gpt-strong", "messages": [{"role": "user", "content": "Find and summarize the routing policy."}]})
    rec.set_turn_output(request_id=9001, response_text="Calling search.", tool_calls=[{"function": {"name": "search"}}], finish_reason="tool_calls", cost_usd=0.10, latency_ms=1000)
    rec.record_tool_result(name="search", arguments={"q": "routing policy"}, result="The routing policy uses a learned bandit.")
    rec.begin_turn({"model": "gpt-strong", "messages": []})
    rec.set_turn_output(request_id=9002, response_text="The routing policy uses a learned bandit.", tool_calls=[], finish_reason="stop", cost_usd=0.05, latency_ms=500)
    rec.finalize()
    return await byte_recorder.persist_bundle(session, rec)


def test_run_diff_end_to_end_replays_with_pinned_tools_and_signs() -> None:
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = Organization(name="Diff Org", slug=f"diff-{int(time.time()*1000)%100000}")
            session.add(org)
            await session.flush()
            org_id = int(org.id)
            await session.commit()
            bundle_id = await _seed_bundle(session, org_id)

            seen_pinned: list[str] = []

            async def fake_runner(_session: Any, _org_id: int, *, turn: dict[str, Any], to_model: str | None, to_preset: str | None) -> dict[str, Any]:
                # The candidate replays the SAME tool sequence (the pinned environment is fixed) but is
                # cheaper + faster -- a clean dominant counterfactual. We prove the recorded tool result
                # is what would feed the loop by exercising the pinned tool_exec the orchestrator builds.
                pinned = byte_run_diff.pinned_tool_exec_for_turn(turn.get("tool_results") or [])
                for call in turn.get("tool_calls") or []:
                    name = (call.get("function") or {}).get("name") or call.get("name") or ""
                    seen_pinned.append(await pinned(str(name), {}))
                return {
                    "content": str(turn.get("content") or ""),
                    "tool_calls": list(turn.get("tool_calls") or []),
                    "cost_usd": round(float(turn.get("cost_usd") or 0.0) * 0.6, 10),
                    "latency_ms": int(int(turn.get("latency_ms") or 0) * 0.7),
                }

            envelope = await byte_run_diff.run_diff(
                session, org_id, bundle_id=bundle_id, to_model="gpt-cheap", samples=3, turn_runner=fake_runner, generated_at=_GENERATED_AT,
            )

            # The recorded tool result was fed back to the candidate (pinned environment).
            assert "learned bandit" in seen_pinned[0]

            # The envelope is a valid signed byte_attest payload verifiable offline for this org.
            ok, reason = byte_attest.verify_for_org(org_id, envelope)
            assert ok is True, reason
            assert envelope["schema_version"] == byte_run_diff.RUN_DIFF_SCHEMA_VERSION

            payload = envelope["payload"]
            assert payload["bundle_id"] == bundle_id
            assert payload["from"]["model"] == "gpt-strong"
            assert payload["to"]["model"] == "gpt-cheap"
            assert payload["samples"] == 3
            # Candidate is 40% cheaper across both turns -> negative mean cost delta with a finite CI.
            assert payload["cost_delta_pct"] < 0
            lo, hi = payload["ci"]["cost_delta_pct_ci95"]
            assert lo > float("-inf") and hi < float("inf")
            # Identical tool sequence (pinned) and matching output -> zero divergence + dominant.
            assert payload["tool_sequence_divergence"] == 0
            assert payload["output_similarity"] >= 0.85
            assert payload["dominance_status"] == "dominant"
            assert "pinned tool results" in payload["note"]

    asyncio.run(_run())


def test_run_diff_signs_to_preset_in_payload() -> None:
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = Organization(name="Preset Diff Org", slug=f"preset-diff-{int(time.time()*1000)%100000}")
            session.add(org)
            await session.flush()
            org_id = int(org.id)
            await session.commit()
            bundle_id = await _seed_bundle(session, org_id)

            seen: list[tuple[str | None, str | None]] = []

            async def fake_runner(_session: Any, _org_id: int, *, turn: dict[str, Any], to_model: str | None, to_preset: str | None) -> dict[str, Any]:
                seen.append((to_model, to_preset))
                return {
                    "content": str(turn.get("content") or ""),
                    "tool_calls": list(turn.get("tool_calls") or []),
                    "cost_usd": float(turn.get("cost_usd") or 0.0),
                    "latency_ms": int(turn.get("latency_ms") or 0),
                }

            envelope = await byte_run_diff.run_diff(
                session,
                org_id,
                bundle_id=bundle_id,
                to_preset="balanced",
                samples=1,
                turn_runner=fake_runner,
                generated_at=_GENERATED_AT,
            )

            ok, reason = byte_attest.verify_for_org(org_id, envelope)
            assert ok is True, reason
            payload = envelope["payload"]
            assert payload["to_preset"] == "balanced"
            assert payload["to"]["preset"] == "balanced"
            assert seen and all(item == ("gpt-strong", "balanced") for item in seen)

    asyncio.run(_run())


def test_run_diff_unknown_bundle_raises_lookup() -> None:
    async def _run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = Organization(name="Empty Org", slug=f"empty-{int(time.time()*1000)%100000}")
            session.add(org)
            await session.flush()
            await session.commit()
            try:
                await byte_run_diff.run_diff(session, int(org.id), bundle_id="does-not-exist", generated_at=_GENERATED_AT)
            except LookupError as exc:
                assert "BYTE_RUN_BUNDLE_NOT_FOUND" in str(exc)
            else:
                raise AssertionError("expected LookupError for an unknown bundle")

    asyncio.run(_run())


def test_run_diff_default_samples_from_settings() -> None:
    # The endpoint defaults the replicate count to the configured value when none is given.
    assert byte_run_diff.get_settings_samples() == int(get_settings().run_diff_samples)
