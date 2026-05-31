"""Phase 5 measured latency/capability features — engine mapping + parity + flag equivalence,
plus the services-level capability loader and the lowest_latency measured-latency tilt.

Every test asserts the non-negotiable invariant: with BYTE_ROUTER_CAPABILITY_FEATURES off, the
router is byte-for-byte identical to the Phase-1 / heuristic path (no merge, no tilt, no payload).
"""

from __future__ import annotations

import asyncio
import json
import os

from byte_api.config import get_settings
from byte_api.db import SessionLocal, init_db
from byte_api.models import (
    ByteAlias,
    ByteModelCapabilityObservation,
    ByteModelConnection,
    ByteProviderModel,
    Organization,
)
from byte_api.services import (
    _capability_latency_tilt,
    _load_capability_features,
    decide_auto_route,
)
from byte_router import capability_features
from byte_router.engine import feature_vector, make_decision
from byte_router.learned import FEATURE_ORDER, cold_start_model, deserialize, serialize, win_probability

_HARD_PROMPT = (
    "prove the theorem and derive the gradient of the loss function with full mathematical rigor, "
    "then analyze the eigenvalues of the resulting tensor and explain the convergence tradeoffs"
)
_EASY_PROMPT = "hi there"

# The capability feature keys Phase 5 appends to FEATURE_ORDER after the prompt features.
_CAP_KEYS = (
    "cap_observed", "cap_eff_latency_norm", "cap_strong_latency_norm", "cap_latency_gap_norm",
    "cap_eff_pass_rate", "cap_strong_pass_rate", "cap_pass_rate_gap",
    "cap_eff_error_rate", "cap_strong_error_rate",
)


def _set_capability(enabled: bool, *, learned: str = "off") -> None:
    os.environ["BYTE_ROUTER_CAPABILITY_FEATURES"] = "1" if enabled else "0"
    # Pin the learned + bandit + nway modes so the pair pick is the deterministic heuristic and the
    # only variable under test is the capability flag.
    os.environ["BYTE_ROUTER_LEARNED_MODE"] = learned
    os.environ["BYTE_ROUTER_BANDIT_MODE"] = "off"
    os.environ["BYTE_ROUTER_NWAY_MODE"] = "off"
    get_settings.cache_clear()


def _reset_env() -> None:
    for key in (
        "BYTE_ROUTER_CAPABILITY_FEATURES", "BYTE_ROUTER_LEARNED_MODE",
        "BYTE_ROUTER_BANDIT_MODE", "BYTE_ROUTER_NWAY_MODE",
    ):
        os.environ.pop(key, None)
    get_settings.cache_clear()


def _obs(latency_ms: float, pass_rate: float, error_rate: float, count: int) -> dict[str, float]:
    return {
        "avg_latency_ms": latency_ms,
        "verifier_pass_rate": pass_rate,
        "error_rate": error_rate,
        "request_count": count,
    }


# --- Engine-level: append-only invariant + mapping + flag equivalence ------------------------


def test_feature_vector_keys_match_feature_order() -> None:
    # The prompt-only feature_vector must be a superset of FEATURE_ORDER (so win_probability's
    # standardized lookup never misses a key) and the appended capability keys must default to 0.0.
    feats = feature_vector(_HARD_PROMPT)
    assert set(feats).issuperset(set(FEATURE_ORDER))
    for key in _CAP_KEYS:
        assert key in FEATURE_ORDER
        assert feats[key] == 0.0
    # The capability keys are the tail of FEATURE_ORDER (append-only), never interleaved.
    assert FEATURE_ORDER[-len(_CAP_KEYS):] == _CAP_KEYS


def test_capability_features_mapping_and_floor() -> None:
    eff = _obs(latency_ms=200.0, pass_rate=0.80, error_rate=0.05, count=200)
    strong = _obs(latency_ms=2000.0, pass_rate=0.95, error_rate=0.02, count=200)
    cap = capability_features(eff, strong, request_count_floor=20)
    assert cap["cap_observed"] == 1.0
    # Latency gap is signed (eff minus strong) / 4000ms scale: efficiency far faster => negative.
    assert cap["cap_latency_gap_norm"] < 0
    assert cap["cap_eff_latency_norm"] == round(200.0 / 4000.0, 5)
    assert cap["cap_strong_latency_norm"] == round(2000.0 / 4000.0, 5)
    # Pass-rate gap is strong minus efficiency: strong verifies better => positive.
    assert cap["cap_pass_rate_gap"] == round(0.95 - 0.80, 5)
    assert cap["cap_eff_pass_rate"] == 0.80
    assert cap["cap_strong_pass_rate"] == 0.95
    # Floor: either alias below the floor => cost-proxy fallback (empty payload).
    assert capability_features(_obs(200.0, 0.8, 0.05, 5), strong, request_count_floor=20) == {}
    assert capability_features(eff, _obs(2000.0, 0.95, 0.02, 5), request_count_floor=20) == {}
    # Missing observations => empty payload.
    assert capability_features(None, strong, request_count_floor=20) == {}
    assert capability_features(eff, None, request_count_floor=20) == {}


def test_make_decision_flag_off_is_identical() -> None:
    # With the flag unset, a byte_capability_features payload must NOT change the decision.
    _reset_env()
    cap_payload = json.dumps(capability_features(
        _obs(200.0, 0.80, 0.05, 200), _obs(2000.0, 0.95, 0.02, 200), request_count_floor=20,
    ))
    kwargs = dict(
        profile_slug="auto", router_kind="byte_matrix", efficient_alias="cheap",
        strong_alias="strong", threshold=0.5, prompt=_HARD_PROMPT,
    )
    base = make_decision(**kwargs)
    with_cap = make_decision(**kwargs, artifact_config={"byte_capability_features": cap_payload})
    assert with_cap.decision_score == base.decision_score
    assert with_cap.selected_alias == base.selected_alias
    # feature_json carries the 0.0 capability defaults (no merge happened).
    feats = json.loads(with_cap.feature_json)
    assert all(feats[key] == 0.0 for key in _CAP_KEYS)


def test_make_decision_flag_on_merges_features() -> None:
    _set_capability(True, learned="active")
    try:
        cap = capability_features(
            _obs(200.0, 0.80, 0.05, 200), _obs(2000.0, 0.95, 0.02, 200), request_count_floor=20,
        )
        cap_payload = json.dumps(cap)
        # An active learned model whose capability weights are nonzero must reflect the merged
        # signals. Build one from the cold-start priors (which carry the Phase-5 priors).
        model = cold_start_model(org_id=1, kind="byte_matrix")
        model_payload = serialize(model)
        decision = make_decision(
            profile_slug="auto", router_kind="byte_matrix", efficient_alias="cheap",
            strong_alias="strong", threshold=0.5, prompt=_EASY_PROMPT,
            artifact_config={"byte_learned_model": model_payload, "byte_capability_features": cap_payload},
        )
        feats = json.loads(decision.feature_json)
        # The measured keys are now the real values, not 0.0.
        assert feats["cap_observed"] == 1.0
        assert feats["cap_pass_rate_gap"] == cap["cap_pass_rate_gap"]
        assert feats["cap_latency_gap_norm"] == cap["cap_latency_gap_norm"]
        # The learned score with merged capability differs from the same model with no capability
        # (the priors give the capability features nonzero weight), proving the merge feeds scoring.
        loaded = deserialize(model_payload)
        merged_feats = feature_vector(_EASY_PROMPT)
        merged_feats.update({k: float(v) for k, v in cap.items()})
        assert decision.learned_score == round(win_probability(loaded, merged_feats), 5)
        assert win_probability(loaded, merged_feats) != win_probability(loaded, feature_vector(_EASY_PROMPT))
    finally:
        _reset_env()


def test_old_serialized_model_still_scores() -> None:
    # A Phase-1 model serialized BEFORE Phase 5 grew FEATURE_ORDER has a SHORT weight vector
    # (only the 23 prompt features). It must deserialize and score unchanged: win_probability
    # bounds its loop to min(_N, len(weights)) and _vec pads missing keys to 0.0.
    short_len = len(FEATURE_ORDER) - len(_CAP_KEYS)
    legacy = {
        "org_id": 7, "kind": "byte_matrix", "version": 3,
        "weights": [0.1] * short_len, "bias": -0.5,
        "feature_means": [0.0] * short_len, "feature_scales": [1.0] * short_len,
        "n_train": 500, "auc": 0.7, "source": "trained",
    }
    model = deserialize(json.dumps(legacy))
    assert model is not None
    assert len(model.weights) == short_len < len(FEATURE_ORDER)
    # Scores on the new (longer) feature vector — the appended capability keys are simply ignored
    # by the shorter weight vector, so the score is identical to scoring the prompt features alone.
    score = win_probability(model, feature_vector(_HARD_PROMPT))
    assert 0.0 <= score <= 1.0
    cap = capability_features(_obs(200.0, 0.8, 0.05, 200), _obs(2000.0, 0.95, 0.02, 200), request_count_floor=20)
    feats_with_cap = feature_vector(_HARD_PROMPT)
    feats_with_cap.update(cap)
    assert win_probability(model, feats_with_cap) == score


# --- Pure tilt helper ------------------------------------------------------------------------


def test_latency_tilt_only_for_lowest_latency() -> None:
    # Efficiency much faster, equal quality => down-tilt to efficiency, but ONLY for lowest_latency.
    cap = capability_features(_obs(200.0, 0.90, 0.02, 200), _obs(3000.0, 0.90, 0.02, 200), request_count_floor=20)
    lane, trace = _capability_latency_tilt(cap, "precision", "lowest_latency")
    assert lane == "efficiency"
    assert trace["applied"] is True
    # Every other preset is a strict no-op.
    for preset in ("balanced", "max_savings", "reliability_first", "maximum"):
        lane2, trace2 = _capability_latency_tilt(cap, "precision", preset)
        assert lane2 == "precision"
        assert trace2["applied"] is False


def test_latency_tilt_guards_quality_and_error() -> None:
    # Efficiency faster but materially WORSE on the verifier => no down-tilt (quality guard).
    cap = capability_features(_obs(200.0, 0.50, 0.02, 200), _obs(3000.0, 0.95, 0.02, 200), request_count_floor=20)
    lane, _ = _capability_latency_tilt(cap, "precision", "lowest_latency")
    assert lane == "precision"
    # Strong faster but the higher-error lane => no up-tilt (error guard).
    cap2 = capability_features(_obs(3000.0, 0.90, 0.02, 200), _obs(200.0, 0.90, 0.30, 200), request_count_floor=20)
    lane2, _ = _capability_latency_tilt(cap2, "efficiency", "lowest_latency")
    assert lane2 == "efficiency"
    # Within the deadband (near-equal latency) => no tilt either way.
    cap3 = capability_features(_obs(1000.0, 0.90, 0.02, 200), _obs(1010.0, 0.90, 0.02, 200), request_count_floor=20)
    lane3, trace3 = _capability_latency_tilt(cap3, "precision", "lowest_latency")
    assert lane3 == "precision"
    assert trace3["applied"] is False


def test_latency_tilt_noop_without_observation() -> None:
    # Empty cap (cost-proxy fallback) => no-op regardless of preset/lane.
    lane, trace = _capability_latency_tilt({}, "precision", "lowest_latency")
    assert lane == "precision"
    assert trace["applied"] is False


# --- Services-level: loader + decide_auto_route integration ----------------------------------


async def _seed_pair(session, *, label: str, eff_latency: float, strong_latency: float,
                     eff_count: int, strong_count: int) -> tuple[int, str, str]:
    """Fresh org with a cheap (efficiency) + pricey (strong) verified-priced model pair, each with
    a capability observation. Returns (org_id, efficiency_alias, baseline_alias)."""
    org = Organization(name=label)
    session.add(org)
    await session.commit()
    await session.refresh(org)
    connection = ByteModelConnection(
        org_id=org.id, label=f"{label}-conn", base_url_cipher="x", secret_cipher="y",
        adapter_profile="byte_compatible", status="connected",
    )
    session.add(connection)
    await session.commit()
    await session.refresh(connection)
    specs = [
        (f"{label}-cheap", 0.1, 0.2, eff_latency, eff_count),
        (f"{label}-pricey", 2.5, 3.5, strong_latency, strong_count),
    ]
    for alias_name, unit_in, unit_out, latency, count in specs:
        alias = ByteAlias(
            org_id=org.id, endpoint_id=0, alias=alias_name, model_cipher="m",
            input_price_per_million=unit_in, output_price_per_million=unit_out, enabled=True,
        )
        session.add(alias)
        await session.commit()
        await session.refresh(alias)
        session.add(ByteProviderModel(
            org_id=org.id, connection_id=connection.id, alias_id=alias.id,
            model_id=f"{alias_name}-model", byte_alias=f"{label}-{alias_name}",
            display_label=alias_name, enabled=True, compare_enabled=True,
            pricing_status="verified", price_snapshot_id=f"snap-{label}-{alias_name}",
            input_price_per_million=unit_in, output_price_per_million=unit_out, currency="USD",
        ))
        session.add(ByteModelCapabilityObservation(
            org_id=org.id, alias=alias_name, model_id=f"{alias_name}-model",
            request_count=count, avg_latency_ms=latency,
            verifier_pass_rate=0.90, error_rate=0.02,
        ))
        await session.commit()
    return org.id, f"{label}-cheap", f"{label}-pricey"


def test_load_capability_features_flag_and_floor() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            org_id, eff, strong = await _seed_pair(
                session, label="cap-load", eff_latency=200.0, strong_latency=3000.0,
                eff_count=200, strong_count=200,
            )
            # Flag off => '' regardless of observations.
            _set_capability(False)
            try:
                assert await _load_capability_features(session, org_id, eff, strong) == ""
            finally:
                _reset_env()
            # Flag on, both above the floor => a payload with the measured deltas.
            _set_capability(True)
            try:
                payload = await _load_capability_features(session, org_id, eff, strong)
                assert payload
                cap = json.loads(payload)
                assert cap["cap_observed"] == 1.0
                assert cap["cap_latency_gap_norm"] < 0  # efficiency far faster
            finally:
                _reset_env()

        # A second org whose strong alias is under-observed => cost-proxy fallback ('').
        async with SessionLocal() as session:
            org_id, eff, strong = await _seed_pair(
                session, label="cap-floor", eff_latency=200.0, strong_latency=3000.0,
                eff_count=200, strong_count=2,
            )
            _set_capability(True)
            try:
                assert await _load_capability_features(session, org_id, eff, strong) == ""
            finally:
                _reset_env()

    asyncio.run(run())


def test_decide_auto_route_tilt_only_when_flag_on() -> None:
    async def run() -> None:
        await init_db()
        async with SessionLocal() as session:
            # Efficiency (cheap) is far faster than the strong baseline, equal quality.
            org_id, eff, strong = await _seed_pair(
                session, label="cap-tilt", eff_latency=150.0, strong_latency=3000.0,
                eff_count=200, strong_count=200,
            )
            # Flag OFF: no tilt trace, served alias is the plain pair pick.
            _set_capability(False)
            try:
                trace_off: dict = {}
                d_off = await decide_auto_route(
                    session, org_id, _HARD_PROMPT, "byte", preset="lowest_latency", policy_trace=trace_off,
                )
                assert "capability_latency_tilt" not in trace_off
                pair_alias = d_off.selected_alias
                assert pair_alias in {eff, strong}
            finally:
                _reset_env()
            # Flag ON, lowest_latency: the measured-latency trace is recorded, and the served lane
            # never lands on the SLOWER alias (the tilt only ever moves toward lower measured latency).
            _set_capability(True)
            try:
                trace_on: dict = {}
                d_on = await decide_auto_route(
                    session, org_id, _HARD_PROMPT, "byte", preset="lowest_latency", policy_trace=trace_on,
                )
                assert "capability_latency_tilt" in trace_on
                tilt = trace_on["capability_latency_tilt"]
                assert tilt["preset"] == "lowest_latency"
                # cheap is faster; after the tilt the served alias must not be the slow strong one
                # unless the tilt was inapplicable (it never up-tilts toward the slower lane here).
                assert d_on.selected_alias in {eff, strong}
                if tilt["applied"]:
                    assert d_on.selected_alias == eff
                    assert d_on.selected_lane == "efficiency"
                # A non-lowest_latency preset records NO tilt even with the flag on.
                trace_bal: dict = {}
                await decide_auto_route(
                    session, org_id, _HARD_PROMPT, "byte", preset="balanced", policy_trace=trace_bal,
                )
                assert "capability_latency_tilt" not in trace_bal
            finally:
                _reset_env()

    asyncio.run(run())
