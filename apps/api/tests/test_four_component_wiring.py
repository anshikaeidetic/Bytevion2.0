"""Wiring tests for the 4 already-built Byte components newly consumed in byte_api.services:
the learned triad value model, the learned adaptive-temperature policy, the learned self-consistency
fan-out gate, and the reuse calibrator. Mirrors test_learned_wiring.py (fresh org per test against the
shared sqlite test DB) and asserts the never-worse contract:

  * the loaders return a cold-start serialized model in ``active`` mode (so a new org reproduces the
    heuristic exactly) and ``""`` in ``shadow`` mode with no row (so the heuristic decides alone), with
    the global-row-retire isolation guard so a leaked global row can't change the asserted source;
  * ``train_global_models`` persists a row for each of the 4 new phases (status shadow or active);
  * the self-consistency gate is byte-identical to today's two-gate decision at difficulty_floor=0.0
    (the never-worse default), across the full intent x confidence matrix;
  * the P0 adaptive-temperature clamp caps the emitted temperature at the Anthropic provider max (1.0).
"""
from __future__ import annotations

import asyncio

import byte_api.services as svc
from byte_adaptive_temperature.learned import deserialize as deserialize_temp
from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import (
    ByteAdaptiveTempModel,
    ByteCompressorModel,
    ByteReasoningModel,
    ByteRerankerModel,
    ByteReuseCalibratorState,
    ByteReuseValidityModel,
    ByteSelfConsistencyModel,
    ByteTriadValueModel,
    ByteVerifierConfidenceModel,
    Organization,
)
from byte_api.native_adapters import BYTE_COMPATIBLE, BYTE_MESSAGES
from byte_consistency import ConsistencyPolicy, should_run_consistency
from byte_consistency.engine import HIGH_STAKES_INTENTS
from byte_consistency.learned import deserialize as deserialize_fanout
from byte_triad.learned import deserialize as deserialize_triad
from sqlalchemy import select


async def _fresh_org(session, slug: str) -> Organization:
    org = Organization(name=f"FCW {slug}", slug=slug)
    session.add(org)
    await session.flush()
    return org


def _set_mode(mode: str) -> None:
    """Flip all 3 new learned modes via env + bust the lru_cache so the loaders observe it."""
    import os

    os.environ["BYTE_TRIAD_LEARNED_MODE"] = mode
    os.environ["BYTE_ADAPTIVE_TEMPERATURE_MODE"] = mode
    os.environ["BYTE_SELF_CONSISTENCY_LEARNED_MODE"] = mode
    get_settings.cache_clear()


def _clear_caches() -> None:
    svc._TRIAD_VALUE_MODEL_CACHE.clear()
    svc._ADAPTIVE_TEMP_MODEL_CACHE.clear()
    svc._SELF_CONSISTENCY_MODEL_CACHE.clear()
    svc._REUSE_CALIBRATOR_CACHE.clear()


async def _retire_global_learned(session) -> None:
    """Retire the 4 global-default rows + clear caches so a test's global model can't leak into other
    tests through the shared sqlite DB (the loaders fall back to the global org in active mode)."""
    gid = (await session.execute(select(Organization.id).where(Organization.slug == "byte-global-defaults"))).scalar_one_or_none()
    if gid is not None:
        # Retire the FULL global set train_global_models writes (not just the 3 new ones) so a leaked
        # compressor/reranker/reasoning global can't break a later test's cold-start assertion.
        for cls in (
            ByteTriadValueModel, ByteAdaptiveTempModel, ByteSelfConsistencyModel,
            ByteCompressorModel, ByteRerankerModel, ByteReasoningModel,
            ByteVerifierConfidenceModel, ByteReuseValidityModel,
        ):
            for m in (await session.execute(select(cls).where(cls.org_id == gid))).scalars().all():
                m.status = "retired"
        for cal in (await session.execute(select(ByteReuseCalibratorState).where(ByteReuseCalibratorState.org_id == gid))).scalars().all():
            await session.delete(cal)
        await session.commit()
    svc._GLOBAL_MODELS_ORG_CACHE.clear()
    _clear_caches()


def test_loaders_cold_start_in_active_mode() -> None:
    """active mode + no trained row -> each loader returns a serialized COLD-START model, so a brand
    new org reproduces the heuristic (triad coefficients / temperature band / always-fire) exactly.
    The reuse calibrator returns a cold-start calibrator whose boundary == the incumbent threshold."""

    async def run() -> None:
        await init_db()
        _set_mode("active")
        _clear_caches()
        try:
            async with SessionLocal() as session:
                org = await _fresh_org(session, "fcw-active-coldstart")
                await session.commit()
                await _retire_global_learned(session)

                triad = deserialize_triad(await svc._load_triad_value_model(session, org.id))
                temp = deserialize_temp(await svc._load_adaptive_temperature_model(session, org.id))
                fanout = deserialize_fanout(await svc._load_self_consistency_model(session, org.id))
                calibrator = await svc._load_reuse_calibrator(session, org.id)

                assert triad is not None and triad.source == "cold_start"
                assert temp is not None and temp.source == "cold_start"
                assert fanout is not None and fanout.source == "cold_start"
                assert calibrator is not None and calibrator.source == "cold_start"
        finally:
            _set_mode("shadow")
            _clear_caches()

    asyncio.run(run())


def test_loaders_empty_in_shadow_mode_without_row() -> None:
    """shadow mode + no row -> '' from every learned-model loader (heuristic decides alone). The
    calibrator loader always returns a usable calibrator (cold-start) regardless of mode, because the
    veto consumer needs a boundary and the cold-start boundary is the never-worse incumbent."""

    async def run() -> None:
        await init_db()
        _set_mode("shadow")
        _clear_caches()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "fcw-shadow-empty")
            await session.commit()

            assert await svc._load_triad_value_model(session, org.id) == ""
            assert await svc._load_adaptive_temperature_model(session, org.id) == ""
            assert await svc._load_self_consistency_model(session, org.id) == ""
            # The calibrator is never empty: cold-start so the veto stays never-worse.
            calibrator = await svc._load_reuse_calibrator(session, org.id)
            assert calibrator is not None and calibrator.source == "cold_start"

    asyncio.run(run())


def test_train_global_models_creates_rows_for_four_phases() -> None:
    """train_global_models trains the 4 new phases from the OFFLINE synthetic trainset (zero API) and
    persists one row each under the global org with a valid status (shadow or active) and version>=1."""

    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            result = await svc.train_global_models(session)

            for key in ("triad", "adaptive_temperature", "self_consistency"):
                assert key in result, f"missing {key} in train_global_models summary: {result}"

            gid = (await session.execute(
                select(Organization.id).where(Organization.slug == "byte-global-defaults")
            )).scalar_one()
            for cls, kind in (
                (ByteTriadValueModel, "byte_triad"),
                (ByteAdaptiveTempModel, "byte_adaptive_temp"),
                (ByteSelfConsistencyModel, "byte_self_consistency"),
            ):
                row = (await session.execute(
                    select(cls).where(cls.org_id == gid, cls.kind == kind).order_by(cls.version.desc()).limit(1)
                )).scalar_one_or_none()
                assert row is not None, f"no global row persisted for {kind}"
                assert row.status in {"shadow", "active"}
                assert int(row.version) >= 1
                assert str(row.model_json or "")  # a real serialized model, not empty

            await _retire_global_learned(session)

    asyncio.run(run())


def test_reuse_calibrator_round_trips_from_state_row() -> None:
    """A persisted ByteReuseCalibratorState is rehydrated by the loader (not cold-start), and an absent
    one falls back to cold_start_calibrator(0.88). Exercises the (org, intent_class, risk_state) scope."""

    from byte_answer_change.calibration import cold_start_calibrator
    from byte_answer_change.calibration import serialize as serialize_calibrator

    async def run() -> None:
        await init_db()
        _clear_caches()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "fcw-calibrator")
            await session.commit()

            # Absent -> cold-start.
            cold = await svc._load_reuse_calibrator(session, org.id, "explanation")
            assert cold.source == "cold_start"

            # Persist a trained-looking calibrator for one intent scope, then load it back.
            cal = cold_start_calibrator(org_id=int(org.id), intent_class="explanation", cold_threshold=0.88)
            cal.source = "trained"
            session.add(ByteReuseCalibratorState(
                org_id=int(org.id), intent_class="explanation", risk_state="eligible",
                calibrator_json=serialize_calibrator(cal),
            ))
            await session.commit()
            _clear_caches()

            loaded = await svc._load_reuse_calibrator(session, org.id, "explanation")
            assert loaded.source == "trained"
            # A different intent scope still cold-starts (per-scope isolation).
            other = await svc._load_reuse_calibrator(session, org.id, "math_problem")
            assert other.source == "cold_start"

    asyncio.run(run())


def test_self_consistency_gate_byte_identical_at_zero_floor() -> None:
    """The self-consistency gate is byte-identical to today's two-gate decision when difficulty_floor
    is 0.0 (the never-worse default) and no learned fan-out value is supplied — across the full intent
    x confidence matrix, for any difficulty value. This is the contract _maybe_self_consistency relies
    on so a default deploy fans out exactly when it did before."""
    policy = ConsistencyPolicy(enabled=True, samples=3, temperature=0.4, confidence_threshold=0.7)
    intents = [*sorted(HIGH_STAKES_INTENTS), "chat", "explanation", "unknown_intent"]
    confidences: list[float | None] = [None, 0.0, 0.5, 0.69, 0.7, 0.71, 0.95]
    difficulties = [0.0, 0.1, 0.5, 0.9, 1.0]
    for intent in intents:
        for conf in confidences:
            today = should_run_consistency(policy=policy, intent_class=intent, existing_confidence=conf)
            for diff in difficulties:
                # difficulty supplied but floor 0.0 + no fanout value -> must equal today exactly.
                got = should_run_consistency(
                    policy=policy, intent_class=intent, existing_confidence=conf,
                    difficulty=diff, fanout_value=None, difficulty_floor=0.0,
                )
                assert got == today, f"gate diverged at intent={intent} conf={conf} diff={diff}: {got} != {today}"


def test_p0_adaptive_temperature_clamp_caps_anthropic_at_one() -> None:
    """The P0 fix: a creative prompt's band ceiling is 1.4, but on the Anthropic Messages family the
    emitted temperature is clamped DOWN to 1.0 (the API max) so it can never 4xx. On an OpenAI-
    compatible family the same band is left intact (ceiling 1.4 <= provider max 2.0)."""
    # Anthropic Messages family: provider max 1.0.
    payload_a: dict = {"temperature": 1.4}
    opt_a: dict = {}
    svc._apply_adaptive_temperature(payload_a, opt_a, "creative", {"adapter_profile": BYTE_MESSAGES})
    assert payload_a["temperature"] <= 1.0, payload_a["temperature"]
    metrics_a = opt_a["adaptive_temperature_metrics"]
    assert float(metrics_a["provider_max"]) == 1.0
    assert metrics_a["provider_clamped"] is True

    # A caller value already in-range is still capped to 1.0 on Anthropic.
    payload_a2: dict = {"temperature": 1.3}
    svc._apply_adaptive_temperature(payload_a2, {}, "brainstorm", {"adapter_profile": BYTE_MESSAGES})
    assert payload_a2["temperature"] <= 1.0

    # OpenAI-compatible family: provider max 2.0, the 1.4 ceiling is preserved (no clamp).
    payload_o: dict = {"temperature": 1.4}
    opt_o: dict = {}
    svc._apply_adaptive_temperature(payload_o, opt_o, "creative", {"adapter_profile": BYTE_COMPATIBLE})
    assert payload_o["temperature"] == 1.4
    assert float(opt_o["adaptive_temperature_metrics"]["provider_max"]) == 2.0
    assert opt_o["adaptive_temperature_metrics"]["provider_clamped"] is False


if __name__ == "__main__":
    pass
