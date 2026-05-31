from __future__ import annotations

import asyncio
import json

from byte_api.db import SessionLocal, init_db
from byte_api.models import ByteRequest
from byte_api.services import _load_learned_router_model, ensure_org, train_router_model
from byte_router.engine import feature_vector, make_decision
from byte_router.learned import deserialize, win_probability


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
