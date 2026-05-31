from __future__ import annotations

import asyncio
import json

from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteRequest, ByteRouterModel, Organization
from byte_api.services import _load_learned_router_model, ensure_org, train_router_model
from byte_router.engine import feature_vector, make_decision
from byte_router.learned import deserialize, win_probability
from sqlalchemy import select


async def _fresh_org(session) -> Organization:
    """A dedicated org per test: the shared sqlite test DB never resets, so isolating each
    test's compare rows is the only way train_router_model's version / active-count assertions
    stay deterministic."""
    org = Organization(name="Router Promo Test", slug="router-promo-test")
    session.add(org)
    await session.flush()
    return org


def test_router_learned_train_load_and_shadow() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await ensure_org(session)
            hard_prompt = "prove the theorem and derive the gradient of the loss function with full rigor"
            easy_prompt = "hi there"
            hard = json.dumps(feature_vector(hard_prompt))
            easy = json.dumps(feature_vector(easy_prompt))
            for i in range(12):
                # Hard prompts: efficiency regressed -> strong was worth it -> label 1.
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    is_comparison=True, compare_side="byte", compare_pair_id=f"rl-h{i}",
                    router_feature_json=hard, dominance_status="regressed",
                    quality_gate_state="failed_verification", quality_guard_score=0.6,
                ))
                # Easy prompts: efficiency held quality -> label 0.
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    is_comparison=True, compare_side="byte", compare_pair_id=f"rl-e{i}",
                    router_feature_json=easy, dominance_status="dominant",
                    quality_gate_state="quality_held", quality_guard_score=0.9,
                ))
            await session.commit()

            model_row = await train_router_model(session, org.id, min_train=4)
            assert model_row.status == "shadow"
            assert model_row.n_train >= 8

            payload = await _load_learned_router_model(session, org.id, "byte_matrix")
            model = deserialize(payload)
            assert model is not None
            # The trained model must rank a hard prompt above an easy one.
            assert win_probability(model, feature_vector(hard_prompt)) > win_probability(model, feature_vector(easy_prompt))

            # Shadow mode (default): the decision records both scores but still routes by the
            # heuristic, so behaviour is unchanged while we collect the comparison.
            decision = make_decision(
                profile_slug="auto", router_kind="byte_matrix", efficient_alias="cheap",
                strong_alias="strong", threshold=0.5, prompt=easy_prompt,
                artifact_config={"byte_learned_model": payload},
            )
            assert decision.learned_score is not None
            assert decision.decision_score == decision.heuristic_score

    asyncio.run(run())


def test_router_learned_promotes_when_model_beats_heuristic() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            # Outcomes the heuristic cannot separate but the learned model can: score_matrix (the
            # heuristic's only signal) is held constant across both classes, while token_count
            # carries all the signal. So heuristic AUC == 0.5 on the holdout and the model clears
            # the gate -> the new model must promote shadow->active.
            strong_worth_it = json.dumps({"score_matrix": 0.5, "token_count": 220.0})
            efficiency_held = json.dumps({"score_matrix": 0.5, "token_count": 6.0})
            for i in range(15):
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    is_comparison=True, compare_side="byte", compare_pair_id=f"pr-h{i}",
                    router_feature_json=strong_worth_it, dominance_status="regressed",
                    quality_gate_state="failed_verification", quality_guard_score=0.7,
                ))
                session.add(ByteRequest(
                    org_id=org.id, surface="byte_compare", alias="auto", status="ok",
                    is_comparison=True, compare_side="byte", compare_pair_id=f"pr-e{i}",
                    router_feature_json=efficiency_held, dominance_status="dominant",
                    quality_gate_state="quality_held", quality_guard_score=0.9,
                ))
            await session.commit()

            first = await train_router_model(session, org.id, min_train=4)
            assert first.status == "active"          # beat the heuristic on the holdout -> promoted
            assert first.holdout_pgr > 0.0
            assert first.version == 1

            # Retrain: a second promotion must retire the prior active so exactly one stays live.
            second = await train_router_model(session, org.id, min_train=4)
            assert second.version == 2
            assert second.status == "active"
            actives = (await session.execute(
                select(ByteRouterModel).where(
                    ByteRouterModel.org_id == org.id,
                    ByteRouterModel.kind == "byte_matrix",
                    ByteRouterModel.status == "active",
                )
            )).scalars().all()
            assert len(actives) == 1
            assert actives[0].version == 2

    asyncio.run(run())


def test_router_train_insufficient_data_raises() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org = await _fresh_org(session)
            try:
                await train_router_model(session, org.id, min_train=50)
            except ValueError as exc:
                assert "INSUFFICIENT" in str(exc)
            else:
                raise AssertionError("expected ValueError for insufficient training data")

    asyncio.run(run())
