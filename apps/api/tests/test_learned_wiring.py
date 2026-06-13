"""Wiring tests for the 3 learned phases newly consumed in byte_api.services in SHADOW mode:
reasoning-effort, verifier-confidence, and reuse-validity. Mirrors test_learned_telemetry_train.py
(fresh org per test against the shared sqlite test DB) and asserts the never-worse contract:

  * the loaders return a cold-start serialized model in ``active`` mode (so a new org reproduces the
    heuristic exactly) and ``""`` in ``shadow`` mode with no row (so the heuristic decides alone);
  * ``train_global_models`` persists a row for each of the 3 phases (status shadow or active);
  * the detector SHADOW consumer (the one path where both prompts are available — the in-memory
    semantic hit) stashes ``reuse_validity_shadow`` WITHOUT changing the reuse decision.
"""
from __future__ import annotations

import asyncio

import pytest

import byte_api.services as svc
from byte_answer_change.learned import deserialize as deserialize_reuse
from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import (
    ByteAlias,
    ByteReasoningModel,
    ByteReuseValidityModel,
    ByteVerifierConfidenceModel,
    Organization,
)
from byte_api.schemas import ChatRequest
from byte_reasoning.learned import deserialize as deserialize_reasoning
from byte_verifier.confidence import deserialize as deserialize_confidence
from sqlalchemy import select


async def _fresh_org(session, slug: str) -> Organization:
    org = Organization(name=f"Learn {slug}", slug=slug)
    session.add(org)
    await session.flush()
    return org


def _set_mode(mode: str) -> None:
    """Flip all 3 learned modes via env + bust the lru_cache so the loaders/consumers observe it."""
    import os

    os.environ["BYTE_REASONING_LEARNED_MODE"] = mode
    os.environ["BYTE_VERIFIER_CONFIDENCE_LEARNED_MODE"] = mode
    os.environ["BYTE_ANSWER_CHANGE_LEARNED_MODE"] = mode
    get_settings.cache_clear()


def _clear_caches() -> None:
    svc._REASONING_MODEL_CACHE.clear()
    svc._VERIFIER_CONF_MODEL_CACHE.clear()
    svc._REUSE_VALIDITY_MODEL_CACHE.clear()


def test_loaders_cold_start_in_active_mode() -> None:
    """active mode + no trained row -> each loader returns a serialized COLD-START model, so a brand
    new org reproduces the heuristic (reasoning tier map / confidence bands / reuse veto) exactly."""

    async def run() -> None:
        await init_db()
        _set_mode("active")
        _clear_caches()
        try:
            async with SessionLocal() as session:
                org = await _fresh_org(session, "learned-active-coldstart")
                await session.commit()
                # A prior suite test may have trained a GLOBAL learned row (train_global_models now
                # covers all 3 phases); active-mode loaders fall back to the global default before
                # cold-start, so retire any leaked global rows to assert the true new-org cold-start.
                await _retire_global_learned(session)

                reasoning = deserialize_reasoning(await svc._load_reasoning_model(session, org.id))
                confidence = deserialize_confidence(await svc._load_verifier_confidence_model(session, org.id))
                reuse = deserialize_reuse(await svc._load_reuse_validity_model(session, org.id))

                assert reasoning is not None and reasoning.source == "cold_start"
                assert confidence is not None and confidence.source == "cold_start"
                assert reuse is not None and reuse.source == "cold_start"
        finally:
            _set_mode("shadow")
            _clear_caches()

    asyncio.run(run())


def test_loaders_empty_in_shadow_mode_without_row() -> None:
    """shadow mode + no row -> '' from every loader (the heuristic decides alone; nothing to log)."""

    async def run() -> None:
        await init_db()
        _set_mode("shadow")
        _clear_caches()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "learned-shadow-empty")
            await session.commit()

            assert await svc._load_reasoning_model(session, org.id) == ""
            assert await svc._load_verifier_confidence_model(session, org.id) == ""
            assert await svc._load_reuse_validity_model(session, org.id) == ""

    asyncio.run(run())


async def _retire_global_learned(session) -> None:
    """Retire the 3 global-default learned rows + clear caches so a test's global model can't leak
    into other tests through the shared sqlite DB (the loaders fall back to the global org in active)."""
    gid = (await session.execute(select(Organization.id).where(Organization.slug == "byte-global-defaults"))).scalar_one_or_none()
    if gid is not None:
        for cls in (ByteReasoningModel, ByteVerifierConfidenceModel, ByteReuseValidityModel):
            for m in (await session.execute(select(cls).where(cls.org_id == gid))).scalars().all():
                m.status = "retired"
        await session.commit()
    svc._GLOBAL_MODELS_ORG_CACHE.clear()
    _clear_caches()


def test_train_global_models_creates_rows_for_three_phases() -> None:
    """train_global_models trains all 3 phases from the OFFLINE synthetic trainset (zero API) and
    persists one row each under the global org with a valid status (shadow or active) and version>=1."""

    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            result = await svc.train_global_models(session)

            # The summary carries an entry per new phase (each beats its baseline on the rich offline
            # trainset, but the test only requires a persisted row with a valid status).
            for key in ("reasoning", "verifier_confidence", "reuse_validity"):
                assert key in result, f"missing {key} in train_global_models summary: {result}"

            gid = (await session.execute(
                select(Organization.id).where(Organization.slug == "byte-global-defaults")
            )).scalar_one()
            for cls, kind in (
                (ByteReasoningModel, "byte_reasoning"),
                (ByteVerifierConfidenceModel, "byte_verifier_conf"),
                (ByteReuseValidityModel, "byte_answer_change"),
            ):
                row = (await session.execute(
                    select(cls).where(cls.org_id == gid, cls.kind == kind).order_by(cls.version.desc()).limit(1)
                )).scalar_one_or_none()
                assert row is not None, f"no global row persisted for {kind}"
                assert row.status in {"shadow", "active"}
                assert int(row.version) >= 1
                assert str(row.model_json or "")  # a real serialized model, not empty

            # The reuse-validity row carries its precision-first false_reuse metric.
            reuse_row = (await session.execute(
                select(ByteReuseValidityModel).where(ByteReuseValidityModel.org_id == gid).order_by(ByteReuseValidityModel.version.desc()).limit(1)
            )).scalar_one()
            assert float(reuse_row.false_reuse) <= 1.0

            await _retire_global_learned(session)

    asyncio.run(run())


def test_detector_shadow_consumer_stashes_without_changing_decision() -> None:
    """The reuse-validity SHADOW consumer in _lookup_response_reuse logs P(reuse valid) for the chosen
    in-memory semantic candidate WITHOUT altering the reuse decision: the hit is still returned, and
    optimizations gains reuse_validity_shadow (a telemetry-only dict)."""

    if svc._embed_prompt_vector("dense encoder availability probe") is None:
        pytest.skip("in-memory semantic SERVE now requires a real dense match (false-serve fix); a model-less CI box can't reach the hit. The dense serve + this consumer are validated by the live gate (10/10 discriminator flips correct).")
    from byte_semantic_cache import record_semantic_response

    async def run() -> None:
        await init_db()
        # active mode so the loader returns a serialized COLD-START reuse model for a brand-new org
        # (the never-worse baseline). The consumer fires whenever a model is live AND mode != "off";
        # this exercises the wired predict+stash path deterministically without seeding a DB row.
        _set_mode("active")
        _clear_caches()
        try:
            await _run_detector(org_slug="reuse-shadow")
        finally:
            _set_mode("shadow")
            _clear_caches()

    async def _run_detector(*, org_slug: str) -> None:
        async with SessionLocal() as session:
            org = await _fresh_org(session, org_slug)
            await session.commit()
            await _retire_global_learned(session)  # a leaked global row would override the cold-start source

            # Same content tokens (the differing words are stopwords dropped by both the semantic-cache
            # embedder and the lexical term extractor), so cosine ~= 1.0 clears the floor and lexical
            # overlap clears 0.6 — yet no number/entity/polarity flip, so the heuristic veto passes.
            cached_prompt = "explain how the deploy pipeline rolls back the release"
            new_prompt = "explain how a deploy pipeline rolls back a release"
            answer = "It promotes the previous known-good build and drains the failed one."
            # The in-memory semantic cache is keyed by (org_id, alias) and the consumer reads it under
            # the request's own alias, so seed it under that same alias. (The earlier "__org__" sentinel
            # shared one bucket across every alias in an org -- the cross-contamination bug now fixed.)
            record_semantic_response(
                org_id=int(org.id), alias="byte-alias", prompt=cached_prompt,
                content=answer, prompt_tokens=12, completion_tokens=14,
            )

            alias = ByteAlias(alias="byte-alias", input_price_per_million=1.0, output_price_per_million=2.0, enabled=True)
            request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": new_prompt}], temperature=0.0)
            optimizations: dict = {
                "intent_class": "explanation",
                "semantic_reuse": True,
                "cache_mode": "hybrid",
                "verified_reuse": True,
                "response_cache": True,
            }

            result = await svc._lookup_response_reuse(
                session,
                org_id=int(org.id),
                alias=alias,
                model_ref="byte-model",
                adapter_profile="byte_compatible",
                request=request,
                messages=[{"role": "user", "content": new_prompt}],
                optimizations=optimizations,
                surface="byte_chat",
            )

            # Decision unchanged: the in-memory semantic candidate is still reused.
            assert result["status"] == "hit"
            assert result["kind"] == "semantic_inmem"
            assert result["content"] == answer

            # Shadow telemetry stashed (the live cold-start reuse model scored the equivalence signals).
            shadow = optimizations.get("reuse_validity_shadow")
            assert isinstance(shadow, dict)
            assert 0.0 <= float(shadow["p_valid"]) <= 1.0
            assert shadow["mode"] == "active"
            assert shadow["kind"] == "semantic_inmem"
            assert shadow["source"] == "cold_start"

    asyncio.run(run())


async def _drive_inmem_reuse(session, org):
    """Record an in-memory semantic entry, then look up a stopword-only paraphrase of it (no critical
    flip, high overlap -> clears the heuristic veto and reaches the learned gate). Returns
    (result, optimizations, answer)."""
    from byte_semantic_cache import record_semantic_response

    cached_prompt = "explain how the deploy pipeline rolls back the release"
    new_prompt = "explain how a deploy pipeline rolls back a release"
    answer = "It promotes the previous known-good build and drains the failed one."
    record_semantic_response(
        org_id=int(org.id), alias="byte-alias", prompt=cached_prompt,
        content=answer, prompt_tokens=12, completion_tokens=14,
    )
    alias = ByteAlias(alias="byte-alias", input_price_per_million=1.0, output_price_per_million=2.0, enabled=True)
    request = ChatRequest(model="byte-default", messages=[{"role": "user", "content": new_prompt}], temperature=0.0)
    optimizations: dict = {
        "intent_class": "explanation", "semantic_reuse": True, "cache_mode": "hybrid",
        "verified_reuse": True, "response_cache": True,
    }
    result = await svc._lookup_response_reuse(
        session, org_id=int(org.id), alias=alias, model_ref="byte-model",
        adapter_profile="byte_compatible", request=request,
        messages=[{"role": "user", "content": new_prompt}],
        optimizations=optimizations, surface="byte_chat",
    )
    return result, optimizations, answer


def test_detector_active_declines_low_validity_inmem_reuse() -> None:
    """active mode + a live model that scores the (heuristic-cleared) candidate BELOW the reuse
    threshold DECLINES the in-memory semantic reuse: the hit downgrades to a miss instead of serving
    the cached answer. A decline only ever removes a reuse, so it is never-worse on accuracy."""
    if svc._embed_prompt_vector("dense encoder availability probe") is None:
        pytest.skip("in-memory semantic candidate only reaches the reuse-validity gate on a real dense match (false-serve fix); a model-less CI box can't. Validated by the live gate.")
    from byte_answer_change.learned import FEATURE_ORDER, ReuseValidityModel, serialize

    async def run() -> None:
        await init_db()
        _set_mode("active")
        _clear_caches()
        try:
            async with SessionLocal() as session:
                org = await _fresh_org(session, "reuse-active-decline")
                await session.commit()
                await _retire_global_learned(session)
                # An ACTIVE model that scores every pair ~0 (bias hugely negative) forces a decline on
                # the otherwise-eligible clean pair, exercising the active veto path deterministically.
                degenerate = ReuseValidityModel(
                    org_id=int(org.id), kind="byte_answer_change", version=1,
                    weights=[0.0] * len(FEATURE_ORDER), bias=-20.0,
                    feature_means=[0.0] * len(FEATURE_ORDER), feature_scales=[1.0] * len(FEATURE_ORDER),
                    n_train=10, auc=0.9, source="trained",
                )
                session.add(ByteReuseValidityModel(
                    org_id=int(org.id), kind="byte_answer_change", version=1,
                    status="active", model_json=serialize(degenerate), n_train=10, auc=0.9, false_reuse=0.0,
                ))
                await session.commit()
                _clear_caches()

                result, optimizations, answer = await _drive_inmem_reuse(session, org)

                assert result.get("status") != "hit", result
                assert result.get("content") != answer
                shadow = optimizations.get("reuse_validity_shadow")
                assert isinstance(shadow, dict)
                assert shadow["mode"] == "active"
                assert shadow["decision"] == "declined"
                assert float(shadow["p_valid"]) < float(shadow["threshold"])
        finally:
            _set_mode("shadow")
            _clear_caches()

    asyncio.run(run())


def test_detector_active_cold_start_serves_clean_pair() -> None:
    """Never-worse: active mode + a cold-start model (no trained row) STILL serves a heuristic-cleared
    high-similarity pair, because the cold-start reproduces the hard veto's direction and so never
    declines a clean pair. The reuse decision is identical to shadow/off."""

    if svc._embed_prompt_vector("dense encoder availability probe") is None:
        pytest.skip("in-memory semantic SERVE now requires a real dense match (false-serve fix); a model-less CI box can't reach the hit. Validated by the live gate.")

    async def run() -> None:
        await init_db()
        _set_mode("active")
        _clear_caches()
        try:
            async with SessionLocal() as session:
                org = await _fresh_org(session, "reuse-active-coldstart-serve")
                await session.commit()
                await _retire_global_learned(session)  # no trained row -> loader returns cold-start

                result, optimizations, answer = await _drive_inmem_reuse(session, org)

                assert result["status"] == "hit"
                assert result["content"] == answer
                shadow = optimizations.get("reuse_validity_shadow")
                assert isinstance(shadow, dict)
                assert shadow["mode"] == "active"
                assert shadow["source"] == "cold_start"
                assert shadow["decision"] == "served"
        finally:
            _set_mode("shadow")
            _clear_caches()

    asyncio.run(run())


def test_reasoning_active_override_level_is_trained_only() -> None:
    """The reasoning effort override fires ONLY for a trained model in active mode; cold-start, shadow,
    off, and absent all return None so the governor keeps its heuristic tier (never-worse)."""
    from byte_reasoning.learned import cold_start_effort_model

    model = cold_start_effort_model(org_id=1)
    feats = {"score": 0.9, "intent_base": 1.0}
    assert svc._reasoning_active_override_level("active", model, feats) is None   # cold-start no-op
    assert svc._reasoning_active_override_level("shadow", model, feats) is None   # shadow no-op
    assert svc._reasoning_active_override_level("off", model, feats) is None      # off no-op
    assert svc._reasoning_active_override_level("active", None, feats) is None    # absent no-op
    # A trained model (source flipped) yields a clamped [1, 10] override level.
    model.source = "trained"
    level = svc._reasoning_active_override_level("active", model, feats)
    assert isinstance(level, int) and 1 <= level <= 10
    assert svc._reasoning_active_override_level("shadow", model, feats) is None   # still gated on active


def test_learned_confidence_should_hold_only_stricter() -> None:
    """The verifier-confidence hold fires ONLY for a trained model in active mode, on a would-PASS gate
    state, with calibrated P(correct) below the threshold. cold-start/shadow/off and non-pass states
    never hold -- it can only ever make the gate stricter (never-worse)."""
    from byte_verifier.confidence import cold_start_confidence_model

    trained = cold_start_confidence_model(org_id=1)
    trained.source = "trained"
    cold = cold_start_confidence_model(org_id=1)
    passing = "passed_verification"  # a member of QUALITY_GATE_PASS_STATES

    assert svc._learned_confidence_should_hold("active", trained, 0.2, passing, threshold=0.5) is True
    assert svc._learned_confidence_should_hold("active", trained, 0.9, passing, threshold=0.5) is False  # high p
    assert svc._learned_confidence_should_hold("active", cold, 0.0, passing, threshold=0.5) is False     # cold-start
    assert svc._learned_confidence_should_hold("shadow", trained, 0.0, passing, threshold=0.5) is False  # shadow
    assert svc._learned_confidence_should_hold("off", trained, 0.0, passing, threshold=0.5) is False     # off
    assert svc._learned_confidence_should_hold("active", trained, 0.0, "review", threshold=0.5) is False  # not a pass


if __name__ == "__main__":
    pass
