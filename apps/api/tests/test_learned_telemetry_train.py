"""R3 learned-phase services: per-org reranker training from recorded telemetry, shadow->active
promotion gated on beating the cold-start heuristic, the loaders, and the finalize telemetry
builders. The compressor trainer family was removed with the convicted compression layer."""
from __future__ import annotations

import asyncio
import json

from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteRequest, ByteRerankerModel, Organization
from byte_api.services import (
    _GLOBAL_MODELS_ORG_CACHE,
    _RERANKER_MODEL_CACHE,
    _load_reranker_model,
    _reranker_trace_telemetry,
    autotrain_global_optimizers_if_enabled,
    retrain_learned_models,
    train_global_models,
    train_reranker_model,
)
from byte_rag.learned import deserialize as deserialize_reranker
from sqlalchemy import select


async def _fresh_org(session, slug: str) -> Organization:
    org = Organization(name=f"Learn {slug}", slug=slug)
    session.add(org)
    await session.flush()
    return org


# Reranker: only query_len_norm (cold-start weight 0.0) carries the signal.
_R_NEU = {
    "bm25_rank_norm": 0.5, "bm25_score": 0.5, "semantic_overlap": 1.0, "jaccard": 0.5,
    "dense_cosine": 0.5, "chunk_len_norm": 0.5, "source_match": 0.5, "salience_density": 0.5,
    "position_norm": 0.5,
}


def _reranker_row_json() -> str:
    out = []
    for _ in range(5):
        out.append({"features": {**_R_NEU, "query_len_norm": 0.9}, "label": 1, "weight": 1.0})
        out.append({"features": {**_R_NEU, "query_len_norm": 0.1}, "label": 0, "weight": 1.0})
    return json.dumps(out)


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
            try:
                await train_reranker_model(session, org.id, min_train=50)
            except ValueError as exc:
                assert "INSUFFICIENT" in str(exc) and "RERANKER" in str(exc)
            else:
                raise AssertionError("expected ValueError for RERANKER")

    asyncio.run(run())


def test_loaders_cold_start_when_no_trained_model() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "learn-coldstart")
            await _retire_global_models(session)
            r = deserialize_reranker(await _load_reranker_model(session, org.id))
            assert r is not None and r.source == "cold_start"

    asyncio.run(run())


def test_telemetry_builders_label_only_verified_answers() -> None:
    opt = {"rag_reranker_trace": [
        {"features": {"bm25_score": 0.9}, "retained": 1},
        {"features": {"bm25_score": 0.1}, "retained": 0},
    ]}
    passed = json.loads(_reranker_trace_telemetry(opt, True, 0.8))
    assert [e["label"] for e in passed] == [1, 0]
    assert all(e["weight"] == 0.8 for e in passed)
    assert _reranker_trace_telemetry(opt, False, 0.8) == "[]"
    assert _reranker_trace_telemetry({}, True, 0.8) == "[]"


async def _retire_global_models(session) -> None:
    gid = (await session.execute(select(Organization.id).where(Organization.slug == "byte-global-defaults"))).scalar_one_or_none()
    if gid is not None:
        for m in (await session.execute(select(ByteRerankerModel).where(ByteRerankerModel.org_id == gid))).scalars().all():
            m.status = "retired"
        await session.commit()
    _RERANKER_MODEL_CACHE.clear()
    _GLOBAL_MODELS_ORG_CACHE.clear()


def test_global_default_is_inherited_by_a_new_org() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            result = await train_global_models(session)
            assert result["reranker"]["promoted"] is True

            fresh = await _fresh_org(session, "inherits-global")
            model = deserialize_reranker(await _load_reranker_model(session, fresh.id))
            assert model is not None and model.source == "trained"

            await _retire_global_models(session)
            assert deserialize_reranker(await _load_reranker_model(session, fresh.id)).source == "cold_start"

    asyncio.run(run())


def test_retrain_learned_models_covers_global_and_per_org() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session, "retrain-org")
            for _ in range(6):
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    reranker_trace_json=_reranker_row_json(), compressor_decision_json="{}",
                ))
            await session.commit()
            summary = await retrain_learned_models(session)
            assert "global" in summary and isinstance(summary["orgs"], list)
            assert any(entry["org_id"] == org.id for entry in summary["orgs"])
            await _retire_global_models(session)

    asyncio.run(run())


def test_retrain_job_main_runs_offline_and_exits_zero() -> None:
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
        await autotrain_global_optimizers_if_enabled()
        async with SessionLocal() as session:
            gid = (await session.execute(select(Organization.id).where(Organization.slug == "byte-global-defaults"))).scalar_one_or_none()
            if gid is not None:
                active = (await session.execute(select(ByteRerankerModel).where(ByteRerankerModel.org_id == gid, ByteRerankerModel.status == "active"))).scalars().all()
                assert not active

    asyncio.run(run())
