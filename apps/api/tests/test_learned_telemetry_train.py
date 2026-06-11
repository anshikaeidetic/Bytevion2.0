"""C3/R3 learned-phase services: per-org training from recorded telemetry, shadow->active
promotion gated on beating the cold-start heuristic, the loaders, and the finalize telemetry
builders. Mirrors test_router_learned.py (fresh org per test against the shared sqlite test DB)."""
from __future__ import annotations

import asyncio
import json

from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteCompressorModel, ByteRequest, ByteRerankerModel, Organization
from byte_api.services import (
    _COMPRESSOR_MODEL_CACHE,
    _GLOBAL_MODELS_ORG_CACHE,
    _RERANKER_MODEL_CACHE,
    _compressor_decision_telemetry,
    _load_compressor_model,
    _load_reranker_model,
    _reranker_trace_telemetry,
    autotrain_global_optimizers_if_enabled,
    ensure_global_models_org,
    retrain_learned_models,
    train_compressor_model,
    train_global_models,
    train_reranker_model,
)
from byte_compressor.learned import deserialize as deserialize_compressor
from byte_rag.learned import deserialize as deserialize_reranker
from sqlalchemy import select


async def _fresh_org(session, slug: str) -> Organization:
    org = Organization(name=f"Learn {slug}", slug=slug)
    session.add(org)
    await session.flush()
    return org


# Neutral span: every cold-start-weighted compressor feature held constant, so the heuristic scores
# droppable and keep identically (AUC 0.5). Only position_index (cold-start weight 0.0) carries the
# signal -> a trained model can separate the classes and clear the promotion gate.
_C_NEU = {
    "char_len_norm": 0.5, "token_count_norm": 0.5, "idf_mass": 0.5, "query_overlap": 0.5,
    "is_lead": 0.0, "is_tail": 0.0, "has_number": 0.0, "has_identifier": 0.0, "has_url": 0.0,
    "sentence_share": 0.1, "uppercase_ratio": 0.1,
}
# Reranker: only query_len_norm (cold-start weight 0.0) carries the signal.
_R_NEU = {
    "bm25_rank_norm": 0.5, "bm25_score": 0.5, "semantic_overlap": 1.0, "jaccard": 0.5,
    "dense_cosine": 0.5, "chunk_len_norm": 0.5, "source_match": 0.5, "salience_density": 0.5,
    "position_norm": 0.5,
}


def _compressor_row_json() -> str:
    out = []
    for _ in range(5):
        out.append({"features": {**_C_NEU, "position_index": 0.9}, "label": 1, "weight": 1.0})
        out.append({"features": {**_C_NEU, "position_index": 0.1}, "label": 0, "weight": 1.0})
    return json.dumps(out)


def _reranker_row_json() -> str:
    out = []
    for _ in range(5):
        out.append({"features": {**_R_NEU, "query_len_norm": 0.9}, "label": 1, "weight": 1.0})
        out.append({"features": {**_R_NEU, "query_len_norm": 0.1}, "label": 0, "weight": 1.0})
    return json.dumps(out)


def test_compressor_train_promotes_and_loads() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "c3-promote")
            for _ in range(6):
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    compressor_decision_json=_compressor_row_json(), reranker_trace_json="[]",
                ))
            await session.commit()

            first = await train_compressor_model(session, org.id, min_train=4)
            assert first.status == "active"          # learned model beat the heuristic on the holdout
            assert first.version == 1
            assert first.holdout_pgr > 0.0
            assert first.n_train >= 8

            # The active model loads back and a trained model takes priority over cold-start.
            payload = await _load_compressor_model(session, org.id)
            model = deserialize_compressor(payload)
            assert model is not None and model.source == "trained"

            # Retrain: a second promotion retires the prior active so exactly one stays live.
            second = await train_compressor_model(session, org.id, min_train=4)
            assert second.version == 2 and second.status == "active"
            actives = (await session.execute(
                select(ByteCompressorModel).where(
                    ByteCompressorModel.org_id == org.id, ByteCompressorModel.status == "active",
                )
            )).scalars().all()
            assert len(actives) == 1 and actives[0].version == 2

    asyncio.run(run())


def test_reranker_train_promotes_and_loads() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "r3-promote")
            for _ in range(6):
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    reranker_trace_json=_reranker_row_json(), compressor_decision_json="{}",
                ))
            await session.commit()

            first = await train_reranker_model(session, org.id, min_train=4)
            assert first.status == "active"
            assert first.version == 1 and first.holdout_pgr > 0.0

            payload = await _load_reranker_model(session, org.id)
            model = deserialize_reranker(payload)
            assert model is not None and model.source == "trained"

    asyncio.run(run())


def test_train_insufficient_data_raises() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "learn-empty")
            for fn, code in ((train_compressor_model, "COMPRESSOR"), (train_reranker_model, "RERANKER")):
                try:
                    await fn(session, org.id, min_train=50)
                except ValueError as exc:
                    assert "INSUFFICIENT" in str(exc) and code in str(exc)
                else:
                    raise AssertionError(f"expected ValueError for {code}")

    asyncio.run(run())


def test_loaders_cold_start_when_no_trained_model() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "learn-coldstart")
            # Hermetic premise: "no trained model exists ANYWHERE". Another test file on the same
            # worker (e.g. the scheduled-retrain coverage) may have trained a global-default model
            # into the shared sqlite, which the loaders would legitimately inherit — retire it and
            # clear the loader caches so this test asserts the true cold-start path.
            await _retire_global_models(session)
            # active mode with no row yet -> cold-start model, so a new org is never worse and the
            # request path leaves ranking/compression unchanged (it only uses TRAINED models).
            c = deserialize_compressor(await _load_compressor_model(session, org.id))
            r = deserialize_reranker(await _load_reranker_model(session, org.id))
            assert c is not None and c.source == "cold_start"
            assert r is not None and r.source == "cold_start"

    asyncio.run(run())


def test_telemetry_builders_label_only_verified_answers() -> None:
    # Reranker: retained-in-a-verified-answer == relevant (1); dropped == 0; weight = gate score.
    opt = {"rag_reranker_trace": [
        {"features": {"bm25_score": 0.9}, "retained": 1},
        {"features": {"bm25_score": 0.1}, "retained": 0},
    ]}
    passed = json.loads(_reranker_trace_telemetry(opt, True, 0.8))
    assert [e["label"] for e in passed] == [1, 0]
    assert all(e["weight"] == 0.8 for e in passed)
    # A failed answer is ambiguous -> not labelled.
    assert _reranker_trace_telemetry(opt, False, 0.8) == "[]"
    # No trace at all -> empty.
    assert _reranker_trace_telemetry({}, True, 0.8) == "[]"

    # Compressor: a span dropped from a verified answer was safe to drop (1); kept == 0.
    copt = {"compressor_decision_trace": [
        {"features": {"query_overlap": 0.0}, "dropped": 1},
        {"features": {"query_overlap": 1.0}, "dropped": 0},
    ]}
    cpassed = json.loads(_compressor_decision_telemetry(copt, True, 0.5))
    assert [e["label"] for e in cpassed] == [1, 0]
    assert _compressor_decision_telemetry(copt, False, 0.5) == "[]"


async def _retire_global_models(session) -> None:
    """Retire any global-default models + clear the loader caches so a test's global model can't
    leak into other tests through the shared sqlite DB (the loaders fall back to the global org)."""
    gid = (await session.execute(select(Organization.id).where(Organization.slug == "byte-global-defaults"))).scalar_one_or_none()
    if gid is not None:
        for cls in (ByteCompressorModel, ByteRerankerModel):
            for m in (await session.execute(select(cls).where(cls.org_id == gid))).scalars().all():
                m.status = "retired"
        await session.commit()
    _COMPRESSOR_MODEL_CACHE.clear()
    _RERANKER_MODEL_CACHE.clear()
    _GLOBAL_MODELS_ORG_CACHE.clear()


def test_global_default_is_inherited_by_a_new_org() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            gorg = await ensure_global_models_org(session)
            for _ in range(6):  # separable compressor telemetry under the GLOBAL org
                session.add(ByteRequest(
                    org_id=gorg.id, surface="byte_compare", alias="auto", status="ok",
                    compressor_decision_json=_compressor_row_json(), reranker_trace_json="[]",
                ))
            await session.commit()
            result = await train_global_models(session)
            assert result["compressor"]["promoted"] is True

            # A brand-new org with no model of its own inherits the promoted global default
            # (source == trained), NOT the bare cold-start heuristic.
            fresh = await _fresh_org(session, "inherits-global")
            model = deserialize_compressor(await _load_compressor_model(session, fresh.id))
            assert model is not None and model.source == "trained"

            await _retire_global_models(session)
            # After retirement the same new org falls back to cold-start again.
            assert deserialize_compressor(await _load_compressor_model(session, fresh.id)).source == "cold_start"

    asyncio.run(run())


def test_retrain_learned_models_covers_global_and_per_org() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "retrain-org")
            for _ in range(6):
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    compressor_decision_json=_compressor_row_json(), reranker_trace_json="[]",
                ))
            await session.commit()
            summary = await retrain_learned_models(session)
            assert "global" in summary and isinstance(summary["orgs"], list)
            assert any(entry["org_id"] == org.id for entry in summary["orgs"])
            await _retire_global_models(session)

    asyncio.run(run())


def test_train_global_models_from_synthetic_promotes_and_is_inherited() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            # Trains both globals from the OFFLINE synthetic dataset — zero provider/API calls.
            result = await train_global_models(session)
            assert result["compressor"]["promoted"] is True
            assert result["reranker"]["promoted"] is True

            # Any org with no model of its own inherits BOTH promoted globals (source == trained).
            fresh = await _fresh_org(session, "inherits-synthetic")
            assert deserialize_compressor(await _load_compressor_model(session, fresh.id)).source == "trained"
            assert deserialize_reranker(await _load_reranker_model(session, fresh.id)).source == "trained"

            await _retire_global_models(session)
            assert deserialize_compressor(await _load_compressor_model(session, fresh.id)).source == "cold_start"

    asyncio.run(run())


def test_retrain_job_main_runs_offline_and_exits_zero() -> None:
    # The scheduled ECS entrypoint: runs the full offline retrain (global synthetic + per-org),
    # prints a summary, and exits 0 — no HTTP, no provider/API calls.
    from byte_api.retrain_job import main, run_retrain

    asyncio.run(init_db())
    summary = asyncio.run(run_retrain())
    assert "global" in summary and isinstance(summary.get("orgs"), list)
    assert main() == 0

    async def _cleanup() -> None:
        async with SessionLocal() as session:
            await _retire_global_models(session)

    asyncio.run(_cleanup())


def test_autotrain_is_noop_when_disabled() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            await _retire_global_models(session)
        # Default flag is off (tests/local): the startup hook must neither train nor raise.
        await autotrain_global_optimizers_if_enabled()
        async with SessionLocal() as session:
            gid = (await session.execute(select(Organization.id).where(Organization.slug == "byte-global-defaults"))).scalar_one_or_none()
            if gid is not None:
                active = (await session.execute(select(ByteCompressorModel).where(ByteCompressorModel.org_id == gid, ByteCompressorModel.status == "active"))).scalars().all()
                assert not active

    asyncio.run(run())


if __name__ == "__main__":
    pass
